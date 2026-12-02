//! Minimal streaming chat client for a running attune proxy.
//!
//! The CLI keeps this logic here so `attune chat` (and later `attune run`) can
//! reuse it in-process. Requests are plain HTTP with `stream: true`; the SSE
//! body is parsed by [`parse_sse_line`] as it arrives, so tokens reach the
//! caller immediately.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use ureq::Agent;

use crate::ServeError;

/// One turn in the conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    /// The message text.
    pub content: String,
}

/// Token count and decode speed for one reply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChatStats {
    /// Tokens generated in the reply.
    pub tokens: u64,
    /// Decode speed in tokens per second.
    pub tokens_per_s: f64,
    /// Tokens in the whole conversation after this reply.
    ///
    /// llama-server reports the cached prefix (`cache_n`), the prompt
    /// (`prompt_n`) and the generated tokens (`predicted_n`) separately. The
    /// sum is what the next reply starts from, so it is also what the context
    /// meter shows.
    pub context_tokens: u64,
}

/// What a single SSE line means.
#[derive(Debug, Clone, PartialEq)]
pub enum SseEvent {
    /// A content delta to print.
    Delta(String),
    /// A `reasoning_content` delta (the model's thinking, not the reply).
    Reasoning(String),
    /// `data: [DONE]`; the reply is complete.
    Done,
    /// llama-server's final `timings` block.
    Timings {
        predicted_n: u64,
        predicted_per_second: f64,
        /// `cache_n + prompt_n + predicted_n`.
        context_tokens: u64,
    },
    /// Anything else: empty lines, `:` comments, keep-alives, unknown chunks.
    Ignore,
}

/// Parse one line of an OpenAI-style SSE stream.
pub fn parse_sse_line(line: &str) -> SseEvent {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some(rest) = line.strip_prefix("data:") else {
        return SseEvent::Ignore;
    };
    let data = rest.trim();
    if data.is_empty() {
        return SseEvent::Ignore;
    }
    if data == "[DONE]" {
        return SseEvent::Done;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
        return SseEvent::Ignore;
    };
    if let Some(timings) = value.get("timings") {
        let n = timings
            .get("predicted_n")
            .and_then(serde_json::Value::as_u64);
        let rate = timings
            .get("predicted_per_second")
            .and_then(serde_json::Value::as_f64);
        if let (Some(predicted_n), Some(predicted_per_second)) = (n, rate) {
            let field = |name: &str| {
                timings
                    .get(name)
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
            };
            let context_tokens = field("cache_n") + field("prompt_n") + predicted_n;
            return SseEvent::Timings {
                predicted_n,
                predicted_per_second,
                context_tokens,
            };
        }
    }
    if let Some(reasoning) = value
        .pointer("/choices/0/delta/reasoning_content")
        .and_then(serde_json::Value::as_str)
        && !reasoning.is_empty()
    {
        return SseEvent::Reasoning(reasoning.to_string());
    }
    if let Some(delta) = value
        .pointer("/choices/0/delta/content")
        .and_then(serde_json::Value::as_str)
        && !delta.is_empty()
    {
        return SseEvent::Delta(delta.to_string());
    }
    SseEvent::Ignore
}

/// One streamed piece handed to [`ChatClient::send`]'s callback.
///
/// Reasoning text arrives before the visible reply for models that separate
/// their thinking from the answer. The client reports both; the caller decides
/// what to show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDelta<'a> {
    /// A reasoning/thinking delta.
    Thinking(&'a str),
    /// A visible reply delta to print.
    Text(&'a str),
}

/// Per-request thinking switch for chat templates that support one.
///
/// `Default` sends nothing, so the server keeps its own choice and requests
/// are unchanged from before this switch existed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Thinking {
    /// Leave the model's chat template alone.
    #[default]
    Default,
    /// Ask the template to enable thinking.
    On,
    /// Ask the template to disable thinking.
    Off,
}

/// The reply, its reasoning and the decode statistics from one complete request.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    /// The visible reply. Empty is allowed when the model only produced reasoning.
    pub text: String,
    /// The reasoning text, or `""` when the server sent none.
    pub reasoning: String,
    /// Generated tokens, from `timings` or `usage.completion_tokens`.
    pub tokens: u64,
    /// Decode speed in tokens per second; 0 when only `usage` was available.
    pub tokens_per_s: f64,
}

/// A streaming chat conversation with an OpenAI-compatible server.
pub struct ChatClient {
    url: String,
    api_key: Option<String>,
    history: Vec<Message>,
    thinking: Thinking,
    agent: Agent,
    cancelled: Arc<AtomicBool>,
}

/// Closes the client's current connection, including a blocked streaming read.
pub struct ChatCancellation {
    agent: Agent,
    cancelled: Arc<AtomicBool>,
}

impl ChatCancellation {
    /// Permanently shut down this client. Use a new client for the next turn.
    pub fn cancel(self) {
        self.cancelled.store(true, Ordering::Release);
        self.agent.shutdown();
    }
}

/// Build the OpenAI-shaped request body shared by streaming and complete calls.
///
/// `Default` thinking and absent `max_tokens`/`sampling` leave no trace, so the
/// body matches what earlier versions sent.
fn request_body(
    messages: &[Message],
    stream: bool,
    thinking: Thinking,
    max_tokens: Option<u32>,
    sampling: Option<&serde_json::Value>,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": "attune",
        "stream": stream,
        "messages": messages,
    });
    let Some(fields) = body.as_object_mut() else {
        return body;
    };
    let enable_thinking = match thinking {
        Thinking::Default => None,
        Thinking::On => Some(true),
        Thinking::Off => Some(false),
    };
    if let Some(enable) = enable_thinking {
        fields.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({ "enable_thinking": enable }),
        );
    }
    if let Some(max_tokens) = max_tokens {
        fields.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
    }
    if let Some(serde_json::Value::Object(extra)) = sampling {
        for (key, value) in extra {
            fields.insert(key.clone(), value.clone());
        }
    }
    body
}

impl ChatClient {
    /// Create a client. `system` (when set) is kept as the first message and
    /// survives [`ChatClient::clear`].
    pub fn new(url: impl Into<String>, api_key: Option<String>, system: Option<String>) -> Self {
        let mut history = Vec::new();
        if let Some(system) = system {
            history.push(Message {
                role: "system".to_string(),
                content: system,
            });
        }
        Self {
            url: url.into(),
            api_key,
            history,
            thinking: Thinking::Default,
            agent: chat_agent(),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Set the per-request thinking switch (default: leave it to the model).
    pub fn with_thinking(mut self, thinking: Thinking) -> Self {
        self.thinking = thinking;
        self
    }

    /// Restore the full conversation, including its system message if present.
    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    /// Obtain a handle that can stop a request from another thread.
    pub fn cancellation(&self) -> ChatCancellation {
        ChatCancellation {
            agent: self.agent.clone(),
            cancelled: self.cancelled.clone(),
        }
    }

    /// Read the active model identifier advertised by the server.
    pub fn model_id(&self) -> Result<Option<String>, ServeError> {
        let endpoint = format!("{}/v1/models", self.url.trim_end_matches('/'));
        let mut request = self.agent.get(&endpoint);
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let mut response = request
            .config()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .call()
            .map_err(|error| map_send_error(error, &self.url))?;
        if !response.status().is_success() {
            return Err(ServeError::Chat(format!(
                "server returned HTTP {} while listing models",
                response.status().as_u16(),
            )));
        }
        let body = response
            .body_mut()
            .read_to_string()
            .map_err(|error| map_send_error(error, &self.url))?;
        let model_list: serde_json::Value = serde_json::from_str(&body)
            .map_err(|error| ServeError::Chat(format!("reading model list: {error}")))?;
        Ok(model_list
            .pointer("/data/0/id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned))
    }

    /// The server base URL this client talks to.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The conversation so far, including the system message when there is one.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Forget every turn but the system message.
    pub fn clear(&mut self) {
        let system = self
            .history
            .first()
            .filter(|message| message.role == "system")
            .cloned();
        self.history.clear();
        if let Some(system) = system {
            self.history.push(system);
        }
    }

    /// Send one user message, streaming reply deltas through `on_delta`.
    ///
    /// A successful call appends the user and assistant messages to the
    /// history. Reasoning deltas are reported as [`ChatDelta::Thinking`] but
    /// are not stored in the history. Tokens and speed come from
    /// llama-server's `timings` when it sends them, otherwise from the text
    /// delta count over the elapsed time.
    pub fn send(
        &mut self,
        user: &str,
        on_delta: &mut dyn FnMut(ChatDelta<'_>),
    ) -> Result<ChatStats, ServeError> {
        let mut messages = self.history.clone();
        messages.push(Message {
            role: "user".to_string(),
            content: user.to_string(),
        });
        let body = request_body(&messages, true, self.thinking, None, None).to_string();

        let endpoint = format!("{}/v1/chat/completions", self.url.trim_end_matches('/'));
        let mut request = self
            .agent
            .post(endpoint.as_str())
            .header("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }

        let started = Instant::now();
        let response = request
            .send(body.as_str())
            .map_err(|error| map_send_error(error, &self.url))?;

        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            let mut response = response;
            let detail = match response.body_mut().read_to_string() {
                Ok(body) => body,
                Err(error) => format!("<could not read body: {error}>"),
            };
            let snippet: String = detail.chars().take(300).collect();
            let hint = if status == 401 {
                " (check --api-key)"
            } else {
                ""
            };
            return Err(ServeError::Chat(format!(
                "server returned HTTP {status}{hint}: {snippet}"
            )));
        }

        let reader = response.into_body().into_reader();
        let mut reader = BufReader::new(reader);
        let mut line = String::new();
        let mut assistant = String::new();
        let mut chunks: u64 = 0;
        let mut timings: Option<(u64, f64, u64)> = None;

        loop {
            if self.cancelled.load(Ordering::Acquire) {
                return Err(ServeError::Chat("request cancelled".into()));
            }
            line.clear();
            let read = reader
                .read_line(&mut line)
                .map_err(|error| ServeError::Chat(format!("reading stream: {error}")))?;
            if read == 0 {
                break;
            }
            match parse_sse_line(&line) {
                SseEvent::Delta(delta) => {
                    assistant.push_str(&delta);
                    chunks += 1;
                    on_delta(ChatDelta::Text(&delta));
                }
                SseEvent::Reasoning(reasoning) => {
                    on_delta(ChatDelta::Thinking(&reasoning));
                }
                SseEvent::Done => break,
                SseEvent::Timings {
                    predicted_n,
                    predicted_per_second,
                    context_tokens,
                } => timings = Some((predicted_n, predicted_per_second, context_tokens)),
                SseEvent::Ignore => {}
            }
        }

        if self.cancelled.load(Ordering::Acquire) {
            return Err(ServeError::Chat("request cancelled".into()));
        }

        let stats = match timings {
            Some((tokens, tokens_per_s, context_tokens)) => ChatStats {
                tokens,
                tokens_per_s,
                context_tokens,
            },
            None => {
                let seconds = started.elapsed().as_secs_f64();
                ChatStats {
                    tokens: chunks,
                    tokens_per_s: if seconds > 0.0 {
                        chunks as f64 / seconds
                    } else {
                        0.0
                    },
                    // Without timings only the generated chunks are known.
                    context_tokens: chunks,
                }
            }
        };

        self.history.push(Message {
            role: "user".to_string(),
            content: user.to_string(),
        });
        self.history.push(Message {
            role: "assistant".to_string(),
            content: assistant,
        });
        Ok(stats)
    }

    /// Send one complete (non-streamed) request and return the reply text.
    ///
    /// The GUI uses this to summarize an over-long conversation. It posts the
    /// same OpenAI-compatible shape as [`ChatClient::send`] but reads
    /// `choices[0].message.content` from a single JSON body instead of SSE.
    pub fn complete(&self, messages: &[Message]) -> Result<String, ServeError> {
        let body = request_body(messages, false, self.thinking, None, None).to_string();
        let value = self.post_completion(&body)?;
        value
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned)
            .ok_or_else(|| ServeError::Chat("server returned an empty summary".into()))
    }

    /// Send one complete request and return the reply, reasoning and decode stats.
    ///
    /// Unlike [`ChatClient::complete`], an empty reply is not an error: it is a
    /// completion the eval scores as wrong, and a model that only produced
    /// reasoning is exactly that case. `max_tokens` and the keys of `sampling`
    /// are merged into the request body when given.
    pub fn complete_with_stats(
        &self,
        messages: &[Message],
        max_tokens: Option<u32>,
        sampling: Option<&serde_json::Value>,
    ) -> Result<Completion, ServeError> {
        let body = request_body(messages, false, self.thinking, max_tokens, sampling).to_string();
        let value = self.post_completion(&body)?;

        let text = value
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let reasoning = value
            .pointer("/choices/0/message/reasoning_content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let timings = value
            .pointer("/timings/predicted_n")
            .and_then(serde_json::Value::as_u64)
            .zip(
                value
                    .pointer("/timings/predicted_per_second")
                    .and_then(serde_json::Value::as_f64),
            );
        let (tokens, tokens_per_s) = match timings {
            Some((tokens, tokens_per_s)) => (tokens, tokens_per_s),
            None => (
                value
                    .pointer("/usage/completion_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
                // Without timings there is no elapsed time to divide by.
                0.0,
            ),
        };

        Ok(Completion {
            text: text.to_string(),
            reasoning: reasoning.to_string(),
            tokens,
            tokens_per_s,
        })
    }

    /// POST a complete-request body and parse the JSON response.
    fn post_completion(&self, body: &str) -> Result<serde_json::Value, ServeError> {
        let endpoint = format!("{}/v1/chat/completions", self.url.trim_end_matches('/'));
        let mut request = self
            .agent
            .post(endpoint.as_str())
            .header("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request
            .send(body)
            .map_err(|error| map_send_error(error, &self.url))?;
        let status = response.status().as_u16();
        let mut response = response;
        let detail = response
            .body_mut()
            .read_to_string()
            .map_err(|error| ServeError::Chat(format!("reading response: {error}")))?;
        if !(200..300).contains(&status) {
            return Err(http_error(status, &detail));
        }
        if self.cancelled.load(Ordering::Acquire) {
            return Err(ServeError::Chat("request cancelled".into()));
        }
        serde_json::from_str(&detail)
            .map_err(|error| ServeError::Chat(format!("reading response: {error}")))
    }
}

/// Turn a non-2xx llama-server response into the chat error the UI reports.
fn http_error(status: u16, detail: &str) -> ServeError {
    let snippet: String = detail.chars().take(300).collect();
    let hint = if status == 401 {
        " (check --api-key)"
    } else {
        ""
    };
    ServeError::Chat(format!("server returned HTTP {status}{hint}: {snippet}"))
}

/// A local client: never route through `HTTP(S)_PROXY`.
fn chat_agent() -> Agent {
    Agent::config_builder()
        // Non-2xx must reach our status check so the body can be reported.
        .http_status_as_error(false)
        .proxy(None)
        .timeout_connect(Some(Duration::from_secs(5)))
        .build()
        .into()
}

fn map_send_error(error: ureq::Error, url: &str) -> ServeError {
    if connection_refused(&error) {
        ServeError::NoServer {
            url: url.to_string(),
        }
    } else {
        ServeError::Chat(format!("request failed: {error}"))
    }
}

fn connection_refused(error: &ureq::Error) -> bool {
    fn io_refused(error: &std::io::Error) -> bool {
        if error.kind() == std::io::ErrorKind::ConnectionRefused {
            return true;
        }
        error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<std::io::Error>())
            .is_some_and(io_refused)
    }

    match error {
        ureq::Error::Io(error) => io_refused(error),
        ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => true,
        other => {
            let text = other.to_string().to_ascii_lowercase();
            text.contains("connection refused") || text.contains("actively refused")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_deltas() {
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#),
            SseEvent::Delta("Hi".to_string())
        );
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{"content":""}}]}"#),
            SseEvent::Ignore
        );
    }

    #[test]
    fn parses_reasoning_deltas() {
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":"let me think"}}]}"#),
            SseEvent::Reasoning("let me think".to_string())
        );
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":""}}]}"#),
            SseEvent::Ignore
        );
    }

    #[test]
    fn recognises_done_and_ignorable_lines() {
        assert_eq!(parse_sse_line("data: [DONE]"), SseEvent::Done);
        assert_eq!(parse_sse_line(": keep-alive"), SseEvent::Ignore);
        assert_eq!(parse_sse_line(""), SseEvent::Ignore);
        assert_eq!(parse_sse_line("event: ping"), SseEvent::Ignore);
    }

    #[test]
    fn reads_timings_and_ignores_malformed_json() {
        assert_eq!(
            parse_sse_line(
                r#"data: {"choices":[],"timings":{"predicted_n":5,"predicted_per_second":12.5}}"#
            ),
            SseEvent::Timings {
                predicted_n: 5,
                predicted_per_second: 12.5,
                context_tokens: 5,
            }
        );
        assert_eq!(parse_sse_line("data: {not json"), SseEvent::Ignore);
        assert_eq!(
            parse_sse_line(r#"data: {"timings":{"predicted_n":5}}"#),
            SseEvent::Ignore
        );
    }

    #[test]
    fn context_tokens_include_the_cached_prefix_and_the_prompt() {
        assert_eq!(
            parse_sse_line(
                r#"data: {"choices":[],"timings":{"cache_n":1024,"prompt_n":320,"predicted_n":56,"predicted_per_second":12.5}}"#
            ),
            SseEvent::Timings {
                predicted_n: 56,
                predicted_per_second: 12.5,
                context_tokens: 1400,
            }
        );
    }

    #[test]
    fn recognises_a_context_overflow_error() {
        let overflow = ServeError::Chat(
            "server returned HTTP 400: {\"error\":{\"type\":\"exceed_context_size_error\"}}".into(),
        );
        assert!(overflow.is_context_overflow());
        let plain = ServeError::Chat(
            "server returned HTTP 400: {\"error\":\"the request exceeds the available context size\"}"
                .into(),
        );
        assert!(plain.is_context_overflow());
        assert!(!ServeError::Chat("server returned HTTP 500".into()).is_context_overflow());
    }
}
