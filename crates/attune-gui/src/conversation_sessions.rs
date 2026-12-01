use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use attune_serve::{ChatCancellation, ChatClient, ChatDelta, ChatStats, Message, ServeError};
use serde::{Deserialize, Serialize};
use uicraft::prelude::EventProxy;

pub(crate) const WAKE_CHAT: u64 = 3;

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Conversation {
    pub messages: Vec<Message>,
    #[serde(default)]
    pub draft: String,
    #[serde(skip)]
    pub status: String,
    #[serde(default)]
    pub retry: bool,
    /// Index of the first message the model still remembers. Earlier messages
    /// stay on screen, dimmed, under a divider.
    #[serde(default)]
    pub context_start: usize,
    /// Persisted summary of the messages before `context_start`.
    #[serde(default)]
    pub summary: String,
    /// Context tokens llama-server reported after each assistant reply. A
    /// recorded value is cumulative, so the estimate uses the difference
    /// between neighbouring replies. `0` means no measurement.
    #[serde(default)]
    pub usage: Vec<u64>,
    /// llama-server rejected the last request as too long.
    #[serde(skip)]
    pub context_overflow: bool,
}

const SUMMARY_PROMPT: &str = "Summarize the conversation so far in under 200 words. \
     Keep names, numbers, decisions and open questions.";
const SUMMARY_PREFIX: &str = "Summary of earlier conversation: ";
const CHAR_TOKENS: u64 = 4;

fn chars_tokens(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    chars.div_ceil(CHAR_TOKENS)
}

impl Conversation {
    pub fn title(&self) -> String {
        let Some(first) = self.messages.first() else {
            return "New chat".into();
        };
        let mut chars = first
            .content
            .split_whitespace()
            .enumerate()
            .flat_map(|(index, word)| (index > 0).then_some(' ').into_iter().chain(word.chars()));
        let mut title: String = chars.by_ref().take(72).collect();
        if chars.next().is_some() {
            title.push('…');
        }
        title
    }

    pub fn has_content(&self) -> bool {
        !self.messages.is_empty()
            || !self.draft.trim().is_empty()
            || !self.summary.trim().is_empty()
    }

    /// Keep the per-message usage list aligned with the message list.
    pub fn sync_usage(&mut self) {
        self.usage.resize(self.messages.len(), 0);
        self.usage.truncate(self.messages.len());
    }

    /// Record llama-server's context size for the latest assistant reply.
    pub fn record_usage(&mut self, context_tokens: u64) {
        self.sync_usage();
        if let Some(index) = self
            .messages
            .iter()
            .rposition(|message| message.role == "assistant")
            && let Some(slot) = self.usage.get_mut(index)
        {
            *slot = context_tokens;
        }
    }

    /// Estimated tokens in the messages the model will receive.
    ///
    /// Recorded replies contribute their measured difference; everything else
    /// falls back to characters / 4.
    pub fn estimate_tokens(&self) -> u64 {
        self.estimate_from(self.context_start)
    }

    fn estimate_from(&self, start: usize) -> u64 {
        let mut total = if self.summary.trim().is_empty() {
            0
        } else {
            chars_tokens(SUMMARY_PREFIX) + chars_tokens(&self.summary)
        };
        let start = start.min(self.messages.len());
        let mut previous = 0;
        for index in (0..start).rev() {
            if self.messages[index].role == "assistant"
                && let Some(used) = self.usage.get(index).copied().filter(|used| *used > 0)
            {
                previous = used;
                break;
            }
        }
        for (index, message) in self.messages.iter().enumerate().skip(start) {
            if message.role == "assistant"
                && let Some(used) = self.usage.get(index).copied().filter(|used| *used > 0)
            {
                total += used.saturating_sub(previous);
                previous = previous.max(used);
            } else {
                total += chars_tokens(&message.content);
            }
        }
        total
    }

    /// The history sent to the model, summary first, then the remembered tail.
    pub fn request_history(&self) -> Vec<Message> {
        self.request_history_before(self.messages.len())
    }

    fn request_history_before(&self, end: usize) -> Vec<Message> {
        let mut history = Vec::new();
        if !self.summary.trim().is_empty() {
            history.push(Message {
                role: "system".into(),
                content: format!("{SUMMARY_PREFIX}{}", self.summary.trim()),
            });
        }
        let start = self.context_start.min(self.messages.len());
        let end = end.min(self.messages.len());
        if end > start {
            history.extend_from_slice(&self.messages[start..end]);
        }
        history
    }

    /// Whether the context meter should turn into the full-window banner.
    pub fn needs_banner(&self, n_ctx: u32) -> bool {
        let window = f64::from(n_ctx.max(1));
        self.context_overflow || self.estimate_tokens() as f64 >= window * 0.95
    }

    /// Forget whole user/assistant pairs until the estimate fits `ratio` of the
    /// window. Returns whether anything changed.
    pub fn forget_oldest(&mut self, n_ctx: u32, ratio: f64) -> bool {
        let limit = (f64::from(n_ctx.max(1)) * ratio).max(1.0) as u64;
        let was_overflow = self.context_overflow;
        self.context_overflow = false;
        let mut changed = false;
        while self.estimate_tokens() > limit {
            let start = self.context_start.min(self.messages.len());
            if start >= self.messages.len() {
                break;
            }
            let next = self.messages[start..]
                .iter()
                .position(|message| message.role == "assistant")
                .map(|offset| start + offset + 1)
                .filter(|next| *next > start)
                .unwrap_or(self.messages.len());
            self.context_start = next;
            changed = true;
        }
        changed || was_overflow
    }
}

pub(crate) struct Sessions {
    pub entries: Vec<Conversation>,
    pub active: usize,
    pub model: Option<Result<Option<String>, String>>,
    pub model_transitioning: bool,
    pub storage_error: Option<String>,
    /// Context window (`load_config.n_ctx`) of the running profile.
    pub context_window: Option<u32>,
    managed_server: Option<String>,
    path: Option<PathBuf>,
    job: Option<ChatJob>,
    models_rx: Option<mpsc::Receiver<Result<Option<String>, ServeError>>>,
    dirty: bool,
}

impl Sessions {
    #[cfg(test)]
    pub fn local() -> Self {
        Self::open(None)
    }

    #[cfg(not(test))]
    pub fn local() -> Self {
        match attune_fetch::home_dir() {
            Ok(home) => Self::open(Some(home.join("conversations.json"))),
            Err(error) => {
                let mut sessions = Self::open(None);
                sessions.storage_error = Some(format!("Chat history unavailable. {error}"));
                sessions
            }
        }
    }

    pub fn open(path: Option<PathBuf>) -> Self {
        let mut storage_error = None;
        let mut history = Vec::new();
        let mut path = path;
        if let Some(file) = &path {
            match read_history(file) {
                Ok(entries) => history = entries,
                Err(error) => {
                    storage_error = Some(format!("Could not open saved chats. {error}"));
                    path = None;
                }
            }
        }
        let active = history.len();
        history.push(Conversation::default());
        Self {
            entries: history,
            active,
            model: None,
            model_transitioning: false,
            storage_error,
            context_window: None,
            managed_server: None,
            path,
            job: None,
            models_rx: None,
            dirty: false,
        }
    }

    pub fn current(&self) -> &Conversation {
        &self.entries[self.active]
    }

    pub fn switch_to(&mut self, id: usize) {
        self.save();
        self.active = id;
    }

    pub fn new_chat(&mut self) {
        if self.current().has_content() || self.is_generating_here() {
            let id = self
                .entries
                .iter()
                .rposition(|entry| !entry.has_content())
                .unwrap_or_else(|| {
                    self.entries.push(Conversation::default());
                    self.entries.len() - 1
                });
            self.switch_to(id);
        }
    }

    pub fn editing(&mut self, draft: String) {
        self.entries[self.active].draft = draft;
        self.dirty = true;
    }

    pub fn has_server(&self) -> bool {
        self.managed_server.is_some()
    }

    fn client(&self) -> Option<ChatClient> {
        let url = self.managed_server.as_deref()?;
        let key = std::env::var("ATTUNE_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        Some(ChatClient::new(url, key, None))
    }

    pub fn use_managed_server(&mut self, endpoint: Option<&str>) -> bool {
        if self.managed_server.as_deref() == endpoint {
            return false;
        }
        self.stop();
        self.managed_server = endpoint.map(str::to_owned);
        self.models_rx = None;
        self.model = None;
        if endpoint.is_some() {
            for session in &mut self.entries {
                if session.status == UNAVAILABLE {
                    session.status.clear();
                }
            }
        }
        true
    }

    /// Track the running profile's context window for the meter and banner.
    pub fn set_context_window(&mut self, window: Option<u32>) {
        self.context_window = window;
    }

    /// The window the meter measures against. Older profiles default to 2048.
    pub fn context_window(&self) -> u32 {
        self.context_window.unwrap_or(2048)
    }

    pub fn context_used(&self) -> u64 {
        self.current().estimate_tokens()
    }

    /// Whether the full-window banner should replace the error line.
    pub fn needs_context_banner(&self) -> bool {
        self.current().needs_banner(self.context_window())
    }

    /// True for a window small enough that the banner suggests re-tuning.
    pub fn has_old_window(&self) -> bool {
        self.context_window() <= 2048
    }

    /// Continue the current chat by dropping whole pairs from the start.
    pub fn forget_oldest(&mut self) -> bool {
        let window = self.context_window();
        let changed = self.entries[self.active].forget_oldest(window, 0.5);
        if changed {
            self.entries[self.active].status.clear();
            self.dirty = true;
            self.save();
        }
        changed
    }

    pub fn probe(&mut self, proxy: Option<EventProxy>) {
        if self.models_rx.is_some() {
            return;
        }
        let Some(client) = self.client() else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.models_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(client.model_id());
            if let Some(proxy) = proxy {
                proxy.wake(WAKE_CHAT);
            }
        });
    }

    pub fn is_generating_here(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|job| job.session == self.active)
    }

    pub fn is_busy(&self) -> bool {
        self.job.is_some()
    }

    pub fn start(&mut self, retry: bool, proxy: Option<EventProxy>) -> bool {
        if self.is_busy() || self.model_transitioning {
            return false;
        }
        let Some(client) = self.client() else {
            return false;
        };
        let active = self.current();
        let (prompt, history) = if retry {
            let Some(message) = active.messages.last() else {
                return false;
            };
            if !active.retry || message.role != "user" {
                return false;
            }
            (
                message.content.clone(),
                active.request_history_before(active.messages.len() - 1),
            )
        } else {
            if active.draft.trim().is_empty() {
                return false;
            }
            (active.draft.clone(), active.request_history())
        };
        let client = client.with_history(history);
        if !matches!(self.model, Some(Ok(Some(_)))) {
            self.probe(proxy.clone());
        }
        let cancel = client.cancellation();
        let pending = Arc::new(Mutex::new(StreamUpdate::default()));
        let worker_update = Arc::clone(&pending);
        let session = &mut self.entries[self.active];
        session.context_overflow = false;
        if !retry {
            session.draft.clear();
            session.messages.push(Message {
                role: "user".into(),
                content: prompt.clone(),
            });
        }
        session.sync_usage();
        session.status = "Waiting for model…".into();
        session.retry = true;
        self.job = Some(ChatJob {
            session: self.active,
            cancel,
            pending,
            has_reply: false,
            summary: false,
        });
        self.dirty = true;
        self.save();

        std::thread::spawn(move || {
            let mut client = client;
            let result = client.send(&prompt, &mut |delta| {
                StreamUpdate::publish(&worker_update, proxy.as_ref(), |pending| match delta {
                    ChatDelta::Text(text) => pending.text.push_str(text),
                    ChatDelta::Thinking(_) => pending.thinking = true,
                });
            });
            StreamUpdate::publish(&worker_update, proxy.as_ref(), |pending| {
                pending.done = Some(result)
            });
        });
        true
    }

    /// Summarize the remembered part of the conversation in one non-streamed
    /// request, then remember the reply as the persisted summary.
    pub fn start_summary(&mut self, proxy: Option<EventProxy>) -> bool {
        if self.is_busy() || self.model_transitioning {
            return false;
        }
        let Some(client) = self.client() else {
            return false;
        };
        let window = self.context_window();
        let session = &mut self.entries[self.active];
        if session.messages.is_empty() && session.summary.trim().is_empty() {
            return false;
        }
        session.forget_oldest(window, 0.5);
        let mut messages = session.request_history();
        messages.push(Message {
            role: "user".into(),
            content: SUMMARY_PROMPT.into(),
        });
        let cancel = client.cancellation();
        let pending = Arc::new(Mutex::new(StreamUpdate::default()));
        let worker_update = Arc::clone(&pending);
        session.status = "Summarizing…".into();
        self.job = Some(ChatJob {
            session: self.active,
            cancel,
            pending,
            has_reply: false,
            summary: true,
        });
        self.dirty = true;
        self.save();

        std::thread::spawn(move || {
            let result = client.complete(&messages);
            StreamUpdate::publish(&worker_update, proxy.as_ref(), |pending| {
                pending.summary = Some(result);
            });
        });
        true
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        if let Some(result) = self.models_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.model = Some(result.map_err(|error| chat_error(&error)));
            self.models_rx = None;
            changed = true;
        }
        let Some(job) = &mut self.job else {
            return changed;
        };
        let update = job.take_update();
        let session = &mut self.entries[job.session];
        changed |= job.apply(session, &update);
        if let Some(result) = update.summary {
            match result {
                Ok(summary) => {
                    session.summary = summary.trim().to_owned();
                    session.context_start = session.messages.len();
                    // A failed question stays in memory so Retry can resend it.
                    if session.retry
                        && session
                            .messages
                            .last()
                            .is_some_and(|message| message.role == "user")
                    {
                        session.context_start = session.context_start.saturating_sub(1);
                    }
                    session.context_overflow = false;
                    session.status = "Summary saved.".into();
                }
                Err(error) => session.status = chat_error(&error),
            }
            self.job = None;
            self.dirty = true;
            self.save();
            changed = true;
        } else if let Some(result) = update.done {
            if let Err(error) = &result
                && error.is_context_overflow()
            {
                session.context_overflow = true;
                session.status.clear();
            } else {
                session.context_overflow = false;
                session.status = match result {
                    Ok(stats) if job.has_reply => {
                        session.record_usage(stats.context_tokens);
                        format!("{:.1} tok/s", stats.tokens_per_s)
                    }
                    Ok(_) => "The model returned an empty reply.".into(),
                    Err(error) => chat_error(&error),
                };
            }
            session.retry = !job.has_reply;
            self.job = None;
            self.dirty = true;
            self.save();
            changed = true;
        }
        changed
    }

    pub fn stop(&mut self) {
        let Some(mut job) = self.job.take() else {
            return;
        };
        let update = job.take_update();
        let session = &mut self.entries[job.session];
        job.apply(session, &update);
        session.status = if job.summary {
            "Summary cancelled.".into()
        } else {
            "Response stopped.".into()
        };
        if !job.summary {
            session.retry = !job.has_reply;
        }
        job.cancel.cancel();
        self.dirty = true;
        self.save();
    }

    /// Delete the conversation at `id`, cancelling its reply and keeping at
    /// least one empty conversation.
    pub fn delete(&mut self, id: usize) {
        if id >= self.entries.len() {
            return;
        }
        if self.job.as_ref().is_some_and(|job| job.session == id)
            && let Some(job) = self.job.take()
        {
            let _ = job.take_update();
            job.cancel.cancel();
        }
        self.entries.remove(id);
        if let Some(job) = &mut self.job
            && job.session > id
        {
            job.session -= 1;
        }
        if self.active > id {
            self.active -= 1;
        } else if self.active == id {
            self.active = id.min(self.entries.len().saturating_sub(1));
        }
        if self.entries.is_empty() {
            self.entries.push(Conversation::default());
            self.active = 0;
        }
        self.dirty = true;
        self.save();
    }

    pub fn save(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(path) = &self.path {
            match write_history(path, &self.entries) {
                Ok(()) => {
                    self.storage_error = None;
                    self.dirty = false;
                }
                Err(error) => self.storage_error = Some(format!("Could not save chats. {error}")),
            }
        }
    }
}

impl Drop for Sessions {
    fn drop(&mut self) {
        self.stop();
        self.save();
    }
}

struct ChatJob {
    session: usize,
    cancel: ChatCancellation,
    pending: Arc<Mutex<StreamUpdate>>,
    has_reply: bool,
    /// A non-streamed summary request rather than a chat reply.
    summary: bool,
}

impl ChatJob {
    fn take_update(&self) -> StreamUpdate {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(|err| err.into_inner()))
    }

    fn apply(&mut self, session: &mut Conversation, update: &StreamUpdate) -> bool {
        if !update.text.is_empty() {
            if self.has_reply {
                if let Some(last) = session.messages.last_mut() {
                    last.content.push_str(&update.text);
                }
            } else {
                session.messages.push(Message {
                    role: "assistant".into(),
                    content: update.text.clone(),
                });
                self.has_reply = true;
            }
            session.status = "Generating…".into();
            true
        } else if update.thinking && !self.has_reply && session.status != "Thinking…" {
            session.status = "Thinking…".into();
            true
        } else {
            false
        }
    }
}

#[derive(Default)]
struct StreamUpdate {
    text: String,
    thinking: bool,
    done: Option<Result<ChatStats, ServeError>>,
    summary: Option<Result<String, ServeError>>,
    notified: bool,
}

impl StreamUpdate {
    fn publish(queue: &Mutex<Self>, proxy: Option<&EventProxy>, apply: impl FnOnce(&mut Self)) {
        let mut pending = queue.lock().unwrap_or_else(|error| error.into_inner());
        apply(&mut pending);
        let wake = !pending.notified;
        pending.notified = true;
        drop(pending);
        if wake && let Some(proxy) = proxy {
            proxy.wake(WAKE_CHAT);
        }
    }
}

const UNAVAILABLE: &str = "Local server unavailable. Choose Start local model below.";

fn chat_error(error: &ServeError) -> String {
    match error {
        ServeError::NoServer { .. } => UNAVAILABLE.into(),
        error => error.to_string(),
    }
}

fn read_history(path: &Path) -> io::Result<Vec<Conversation>> {
    match fs::File::open(path) {
        Ok(file) => serde_json::from_reader(io::BufReader::new(file)).map_err(io::Error::from),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

fn write_history(path: &Path, entries: &[Conversation]) -> io::Result<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_file_name(format!(
        ".conversations-{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed),
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = io::BufWriter::new(options.open(&temp)?);
    let entries: Vec<_> = entries.iter().filter(|entry| entry.has_content()).collect();
    let result = serde_json::to_writer(&mut file, &entries)
        .map_err(io::Error::from)
        .and_then(|_| file.flush())
        .and_then(|_| file.get_ref().sync_all());
    drop(file);
    let result = result.and_then(|_| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation(text: &str) -> Conversation {
        Conversation {
            messages: vec![Message {
                role: "user".into(),
                content: text.into(),
            }],
            ..Conversation::default()
        }
    }

    fn pair(user: &str, assistant: &str) -> [Message; 2] {
        [
            Message {
                role: "user".into(),
                content: user.into(),
            },
            Message {
                role: "assistant".into(),
                content: assistant.into(),
            },
        ]
    }

    fn job(session: usize) -> ChatJob {
        let cancel = ChatClient::new("http://127.0.0.1:1", None, None).cancellation();
        ChatJob {
            session,
            cancel,
            pending: Arc::new(Mutex::new(StreamUpdate::default())),
            has_reply: false,
            summary: false,
        }
    }

    fn sessions(entries: Vec<Conversation>, active: usize) -> Sessions {
        let mut sessions = Sessions::local();
        sessions.entries = entries;
        sessions.active = active;
        sessions
    }

    #[test]
    fn deleting_the_active_chat_stays_on_its_neighbour() {
        let mut sessions = sessions(
            vec![
                conversation("one"),
                conversation("two"),
                conversation("three"),
            ],
            1,
        );
        sessions.delete(1);
        assert_eq!(sessions.entries.len(), 2);
        assert_eq!(sessions.active, 1);
        assert_eq!(sessions.current().messages[0].content, "three");

        // Deleting the last chat with none after it moves to the previous one.
        sessions.active = 1;
        sessions.delete(1);
        assert_eq!(sessions.entries.len(), 1);
        assert_eq!(sessions.active, 0);
        assert_eq!(sessions.current().messages[0].content, "one");
    }

    #[test]
    fn deleting_another_chat_keeps_the_active_one() {
        let mut sessions = sessions(
            vec![
                conversation("one"),
                conversation("two"),
                conversation("three"),
            ],
            2,
        );
        sessions.delete(0);
        assert_eq!(sessions.entries.len(), 2);
        assert_eq!(sessions.active, 1);
        assert_eq!(sessions.current().messages[0].content, "three");
    }

    #[test]
    fn deleting_the_only_chat_leaves_one_empty_conversation() {
        let mut sessions = sessions(vec![conversation("only")], 0);
        sessions.delete(0);
        assert_eq!(sessions.entries.len(), 1);
        assert_eq!(sessions.active, 0);
        assert!(sessions.current().messages.is_empty());
        assert_eq!(sessions.current().title(), "New chat");
    }

    #[test]
    fn deleting_a_chat_shifts_or_cancels_the_running_job() {
        let mut sessions = sessions(
            vec![
                conversation("one"),
                conversation("two"),
                conversation("three"),
            ],
            0,
        );
        sessions.job = Some(job(2));
        sessions.delete(0);
        assert_eq!(sessions.job.as_ref().expect("job").session, 1);

        sessions.delete(1);
        assert!(sessions.job.is_none());
    }

    #[test]
    fn deleting_a_chat_removes_it_from_the_history_file() {
        let dir =
            std::env::temp_dir().join(format!("attune-sessions-delete-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("test directory");
        let path = dir.join("conversations.json");
        let mut sessions = Sessions::open(Some(path.clone()));
        sessions.entries = vec![conversation("first chat"), conversation("second chat")];
        sessions.active = 0;
        sessions.dirty = true;
        sessions.save();
        let before = fs::read_to_string(&path).expect("history");
        assert!(before.contains("first chat"), "{before}");
        assert!(before.contains("second chat"), "{before}");

        sessions.delete(0);
        let after = fs::read_to_string(&path).expect("history");
        assert!(!after.contains("first chat"), "{after}");
        assert!(after.contains("second chat"), "{after}");
        fs::remove_dir_all(dir).expect("clean fixtures");
    }

    #[test]
    fn forgetting_the_oldest_messages_drops_whole_pairs() {
        let [user, assistant] = pair("First question", "First answer");
        let [user2, assistant2] = pair("Second question", "Second answer");
        let mut chat = Conversation {
            messages: vec![user, assistant, user2, assistant2],
            usage: vec![0, 1_000, 0, 2_000],
            ..Conversation::default()
        };
        // 2_000 recorded tokens is close to the 2_048 window; dropping one
        // pair leaves the measured difference of the second reply.
        assert!(chat.needs_banner(2_048));
        assert!(chat.forget_oldest(2_048, 0.5));
        assert_eq!(chat.context_start, 2);
        assert!(chat.estimate_tokens() <= 1_024);
        assert!(!chat.needs_banner(2_048));
        assert_eq!(chat.request_history()[0].content, "Second question");
    }

    #[test]
    fn a_summary_is_sent_as_a_system_message_before_the_tail() {
        let [user, assistant] = pair("First question", "First answer");
        let [user2, assistant2] = pair("Second question", "Second answer");
        let chat = Conversation {
            messages: vec![user, assistant, user2, assistant2],
            context_start: 2,
            summary: "We chose the RTX 4050.".into(),
            ..Conversation::default()
        };
        let history = chat.request_history();
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].role, "system");
        assert_eq!(
            history[0].content,
            "Summary of earlier conversation: We chose the RTX 4050."
        );
        assert_eq!(history[1].content, "Second question");
        assert_eq!(history[2].content, "Second answer");
    }

    #[test]
    fn history_round_trips_the_new_fields_and_old_files_still_load() {
        let dir =
            std::env::temp_dir().join(format!("attune-sessions-context-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("test directory");
        let path = dir.join("conversations.json");
        let [user, assistant] = pair("Kept question", "Kept answer");
        let mut sessions = Sessions::open(Some(path.clone()));
        sessions.entries = vec![Conversation {
            messages: vec![user, assistant],
            context_start: 1,
            summary: "Earlier summary.".into(),
            usage: vec![0, 1_234],
            ..Conversation::default()
        }];
        sessions.active = 0;
        sessions.dirty = true;
        sessions.save();

        let restored = Sessions::open(Some(path.clone()));
        assert_eq!(restored.entries[0].context_start, 1);
        assert_eq!(restored.entries[0].summary, "Earlier summary.");
        assert_eq!(restored.entries[0].usage, vec![0, 1_234]);

        let old =
            r#"[{"messages":[{"role":"user","content":"Old chat"}],"draft":"","retry":false}]"#;
        fs::write(&path, old).expect("old history");
        let restored = Sessions::open(Some(path));
        assert_eq!(restored.entries[0].messages[0].content, "Old chat");
        assert_eq!(restored.entries[0].context_start, 0);
        assert!(restored.entries[0].summary.is_empty());
        assert!(restored.entries[0].usage.is_empty());
        fs::remove_dir_all(dir).expect("clean fixtures");
    }
}
