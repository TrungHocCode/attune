//! End-to-end streaming chat against a std `TcpListener` stub.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use attune_serve::{ChatClient, ChatDelta, Message, Thinking};

/// The JSON body of a captured request (headers end at the first blank line).
fn request_body(request: &str) -> serde_json::Value {
    let (_, body) = request.split_once("\r\n\r\n").expect("request headers");
    serde_json::from_str(body.trim()).expect("request body is JSON")
}

const SSE_BODY: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"th\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"ink\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
    ": keep-alive\n\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
    "data: {\"choices\":[{\"delta\":{}}],\"timings\":{\"predicted_n\":2,\"predicted_per_second\":42.5}}\n\n",
    "data: [DONE]\n\n",
);

/// Serve one request and return the raw request bytes after answering it.
fn start_stub(body: &'static str) -> (String, JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
    let addr = listener.local_addr().expect("stub addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept request");
        let request = read_request(&mut stream);
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream
            .write_all(response.as_bytes())
            .expect("write response");
        stream.flush().expect("flush response");
        request
    });
    (format!("http://{addr}"), handle)
}

fn read_request(stream: &mut TcpStream) -> String {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    let header_end = loop {
        let read = stream.read(&mut chunk).expect("read request");
        assert!(read > 0, "connection closed before the headers ended");
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break position + 4;
        }
    };
    let headers = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while buffer.len() < header_end + length {
        let read = stream.read(&mut chunk).expect("read request body");
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    String::from_utf8_lossy(&buffer).to_string()
}

#[test]
fn streams_deltas_and_reports_timings() {
    let (url, handle) = start_stub(SSE_BODY);
    let mut client = ChatClient::new(url, Some("secret".to_string()), Some("be nice".to_string()));

    let mut deltas = Vec::new();
    let stats = client
        .send("hi", &mut |delta: ChatDelta<'_>| match delta {
            ChatDelta::Thinking(text) => deltas.push(("think", text.to_string())),
            ChatDelta::Text(text) => deltas.push(("text", text.to_string())),
        })
        .expect("send");

    assert_eq!(
        deltas,
        vec![
            ("think", "th".to_string()),
            ("think", "ink".to_string()),
            ("text", "Hel".to_string()),
            ("text", "lo".to_string()),
        ]
    );
    assert_eq!(stats.tokens, 2);
    assert!((stats.tokens_per_s - 42.5).abs() < 1e-9);

    let history = client.history();
    assert_eq!(history.len(), 3);
    assert_eq!(history[0].role, "system");
    assert_eq!(history[1].role, "user");
    assert_eq!(history[1].content, "hi");
    assert_eq!(history[2].role, "assistant");
    assert_eq!(history[2].content, "Hello");

    let request = handle.join().expect("stub finished");
    assert!(request.contains("\"stream\":true"), "{request}");
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer secret"),
        "{request}"
    );
}

#[test]
fn thinking_off_sends_enable_thinking_false() {
    let (url, handle) = start_stub(SSE_BODY);
    let mut client = ChatClient::new(url, None, None).with_thinking(Thinking::Off);
    client.send("hi", &mut |_delta| {}).expect("send");

    let request = handle.join().expect("stub finished");
    let body = request_body(&request);
    assert_eq!(
        body.pointer("/chat_template_kwargs/enable_thinking")
            .and_then(serde_json::Value::as_bool),
        Some(false),
        "{body}"
    );
}

#[test]
fn thinking_on_sends_enable_thinking_true() {
    let (url, handle) = start_stub(SSE_BODY);
    let mut client = ChatClient::new(url, None, None).with_thinking(Thinking::On);
    client.send("hi", &mut |_delta| {}).expect("send");

    let request = handle.join().expect("stub finished");
    let body = request_body(&request);
    assert_eq!(
        body.pointer("/chat_template_kwargs/enable_thinking")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "{body}"
    );
}

#[test]
fn default_thinking_sends_no_template_kwargs() {
    let (url, handle) = start_stub(SSE_BODY);
    let mut client = ChatClient::new(url, None, None);
    client.send("hi", &mut |_delta| {}).expect("send");

    let request = handle.join().expect("stub finished");
    let body = request_body(&request);
    assert!(
        body.get("chat_template_kwargs").is_none(),
        "default thinking must not change the request: {body}"
    );
}

const STATS_BODY: &str = concat!(
    r#"{"choices":[{"message":{"content":"42","reasoning_content":"40 + 2"}}],"#,
    r#""timings":{"predicted_n":7,"predicted_per_second":21.5}}"#
);

#[test]
fn complete_with_stats_reads_reply_reasoning_and_timings() {
    let (url, handle) = start_stub(STATS_BODY);
    let client = ChatClient::new(url, None, None);
    let messages = vec![Message {
        role: "user".to_string(),
        content: "What is 40 + 2?".to_string(),
    }];
    let sampling = serde_json::json!({"temperature": 0, "top_k": 1, "seed": 0});

    let completion = client
        .complete_with_stats(&messages, Some(16), Some(&sampling))
        .expect("completion");

    assert_eq!(completion.text, "42");
    assert_eq!(completion.reasoning, "40 + 2");
    assert_eq!(completion.tokens, 7);
    assert!((completion.tokens_per_s - 21.5).abs() < 1e-9);

    let request = handle.join().expect("stub finished");
    let body = request_body(&request);
    assert_eq!(body["stream"], false, "{body}");
    assert_eq!(body["max_tokens"], 16, "{body}");
    assert_eq!(body["temperature"], 0, "{body}");
    assert_eq!(body["top_k"], 1, "{body}");
    assert_eq!(body["seed"], 0, "{body}");
}

const USAGE_BODY: &str =
    r#"{"choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":9}}"#;

#[test]
fn complete_with_stats_falls_back_to_usage() {
    let (url, handle) = start_stub(USAGE_BODY);
    let client = ChatClient::new(url, None, None);
    let messages = vec![Message {
        role: "user".to_string(),
        content: "hi".to_string(),
    }];

    let completion = client
        .complete_with_stats(&messages, None, None)
        .expect("completion");

    assert_eq!(completion.text, "ok");
    assert_eq!(completion.reasoning, "");
    assert_eq!(completion.tokens, 9);
    assert_eq!(completion.tokens_per_s, 0.0);

    handle.join().expect("stub finished");
}

const EMPTY_REPLY_BODY: &str = concat!(
    r#"{"choices":[{"message":{"content":"","reasoning_content":"I only thought"}}],"#,
    r#""usage":{"completion_tokens":3}}"#
);

#[test]
fn complete_with_stats_allows_an_empty_reply() {
    let (url, handle) = start_stub(EMPTY_REPLY_BODY);
    let client = ChatClient::new(url, None, None);
    let messages = vec![Message {
        role: "user".to_string(),
        content: "hi".to_string(),
    }];

    let completion = client
        .complete_with_stats(&messages, None, None)
        .expect("an empty reply is still a completion");

    assert_eq!(completion.text, "");
    assert_eq!(completion.reasoning, "I only thought");
    assert_eq!(completion.tokens, 3);
    handle.join().expect("stub finished");
}

#[test]
fn a_refused_connection_points_at_attune_serve() {
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("reserve a port");
        listener.local_addr().expect("local addr").port()
    };
    let url = format!("http://127.0.0.1:{port}");
    let mut client = ChatClient::new(url, None, None);
    let error = client
        .send("hi", &mut |_delta| {})
        .expect_err("no server should be listening");
    assert!(error.to_string().contains("No attune server"), "{error}");
}
