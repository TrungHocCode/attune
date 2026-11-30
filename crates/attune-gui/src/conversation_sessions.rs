use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use attune_serve::{ChatCancellation, ChatClient, ChatDelta, ChatStats, Message, ServeError};
use serde::{Deserialize, Serialize};
use uicraft::prelude::EventProxy;

pub(crate) const WAKE_CHAT: u64 = 3;
#[cfg(not(test))]
const LOCAL_SERVER: &str = "http://127.0.0.1:8080";

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Conversation {
    pub messages: Vec<Message>,
    #[serde(default)]
    pub draft: String,
    #[serde(skip)]
    pub status: String,
    #[serde(default)]
    pub retry: bool,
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
        !self.messages.is_empty() || !self.draft.trim().is_empty()
    }
}

pub(crate) struct Sessions {
    pub entries: Vec<Conversation>,
    pub active: usize,
    pub model: Option<Result<Option<String>, String>>,
    pub model_transitioning: bool,
    pub storage_error: Option<String>,
    server: String,
    managed_server: Option<String>,
    path: Option<PathBuf>,
    job: Option<ChatJob>,
    models_rx: Option<mpsc::Receiver<Result<Option<String>, ServeError>>>,
    dirty: bool,
}

impl Sessions {
    #[cfg(test)]
    pub fn local() -> Self {
        Self::open(None, "http://127.0.0.1:0".into())
    }

    #[cfg(not(test))]
    pub fn local() -> Self {
        match attune_fetch::home_dir() {
            Ok(home) => Self::open(Some(home.join("conversations.json")), LOCAL_SERVER.into()),
            Err(error) => {
                let mut sessions = Self::open(None, LOCAL_SERVER.into());
                sessions.storage_error = Some(format!("Chat history unavailable. {error}"));
                sessions
            }
        }
    }

    pub fn open(path: Option<PathBuf>, server: String) -> Self {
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
            server,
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

    fn client(&self) -> ChatClient {
        let key = std::env::var("ATTUNE_API_KEY")
            .ok()
            .filter(|key| !key.trim().is_empty());
        let url = self.managed_server.as_deref().unwrap_or(&self.server);
        ChatClient::new(url, key, None)
    }

    pub fn use_managed_server(&mut self, endpoint: Option<&str>) -> bool {
        if self.managed_server.as_deref() == endpoint {
            return false;
        }
        if self.job.as_ref().is_some_and(|job| job.managed) {
            self.stop();
        }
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

    pub fn probe(&mut self, proxy: Option<EventProxy>) {
        if self.models_rx.is_some() {
            return;
        }
        let client = self.client();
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
        let active = self.current();
        let (prompt, history) = if retry {
            let Some((message, history)) = active.messages.split_last() else {
                return false;
            };
            if !active.retry || message.role != "user" {
                return false;
            }
            (message.content.clone(), history.to_vec())
        } else {
            if active.draft.trim().is_empty() {
                return false;
            }
            (active.draft.clone(), active.messages.clone())
        };
        let client = self.client().with_history(history);
        if !matches!(self.model, Some(Ok(Some(_)))) {
            self.probe(proxy.clone());
        }
        let cancel = client.cancellation();
        let pending = Arc::new(Mutex::new(StreamUpdate::default()));
        let worker_update = Arc::clone(&pending);
        let session = &mut self.entries[self.active];
        if !retry {
            session.draft.clear();
            session.messages.push(Message {
                role: "user".into(),
                content: prompt.clone(),
            });
        }
        session.status = "Waiting for model…".into();
        session.retry = true;
        self.job = Some(ChatJob {
            session: self.active,
            managed: self.managed_server.is_some(),
            cancel,
            pending,
            has_reply: false,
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
        if let Some(result) = update.done {
            session.status = match result {
                Ok(stats) if job.has_reply => format!("{:.1} tok/s", stats.tokens_per_s),
                Ok(_) => "The model returned an empty reply.".into(),
                Err(error) => chat_error(&error),
            };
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
        session.status = "Response stopped.".into();
        session.retry = !job.has_reply;
        job.cancel.cancel();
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
    managed: bool,
    cancel: ChatCancellation,
    pending: Arc<Mutex<StreamUpdate>>,
    has_reply: bool,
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
