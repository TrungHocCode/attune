use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use uicraft::prelude::*;

use super::{AttuneGuiApp, Tab, ID_NAV_HARDWARE};
use crate::conversation_sessions::{Conversation, Sessions};
use crate::conversations_view::{delete_id, recent_id, EDITOR, MODEL, NEW_CHAT, SEND};

#[test]
fn delete_chat_requires_a_second_press_and_escape_resets_it() {
    fn conversation(text: &str) -> Conversation {
        Conversation {
            messages: vec![attune_serve::Message {
                role: "user".into(),
                content: text.into(),
            }],
            ..Conversation::default()
        }
    }

    let mut app = AttuneGuiApp::new();
    let mut sessions = Sessions::local();
    sessions.entries = vec![conversation("First chat"), conversation("Second chat")];
    sessions.active = 0;
    app.conversations.sessions = sessions;
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );
    let tree = harness.semantics().expect("chat sidebar");
    assert_eq!(
        tree.find(delete_id(0)).expect("delete button").label,
        "Delete chat First chat"
    );

    // One press only arms the confirmation.
    harness.click_node(delete_id(0));
    assert_eq!(harness.app().conversations.sessions.entries.len(), 2);
    assert_eq!(
        harness
            .app()
            .conversations
            .sessions
            .entries
            .iter()
            .map(Conversation::title)
            .collect::<Vec<_>>(),
        vec!["First chat".to_string(), "Second chat".to_string()]
    );

    // Escape resets it, so the next press arms again instead of deleting.
    harness.press_key(Key::Escape);
    harness.click_node(delete_id(0));
    assert_eq!(harness.app().conversations.sessions.entries.len(), 2);

    // The second press on the same row deletes it.
    harness.click_node(delete_id(0));
    let sessions = &harness.app().conversations.sessions;
    assert_eq!(sessions.entries.len(), 1);
    assert_eq!(sessions.entries[0].title(), "Second chat");
    assert_eq!(sessions.active, 0);
}

#[test]
fn chat_without_a_managed_server_keeps_the_draft() {
    let app = AttuneGuiApp::new();
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );
    harness.click_node(NEW_CHAT);
    harness.click_node(EDITOR);
    harness.send_ime_commit("Unsent draft");
    harness.press_key(Key::Enter);

    let sessions = &harness.app().conversations.sessions;
    assert!(!sessions.has_server());
    assert!(!sessions.is_busy());
    assert!(sessions.current().messages.is_empty());
    assert_eq!(sessions.current().draft, "Unsent draft");
    let tree = harness.semantics().expect("conversation layout");
    assert!(tree.find(SEND).expect("send button").disabled);
    assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
}

#[test]
fn model_trigger_fits_its_label_and_leaves_room_for_send() {
    let viewport = Size {
        width: 760.0,
        height: 480.0,
    };
    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut engine = TextEngine::new();
    let mut layout_label = |name: &str, scale: f32| {
        app.conversations.sessions.model = Some(Ok(Some(name.to_owned())));
        app.layout_window_with_text(WindowId::PRIMARY, viewport, scale, &mut engine);
        let tree = app.semantics().unwrap();
        (
            tree.find(MODEL).unwrap().bounds,
            tree.find(SEND).unwrap().bounds,
        )
    };
    for scale in [1.0, 1.25] {
        let (short, _) = layout_label("Phi", scale);
        let (medium, _) = layout_label("Qwen3-1.7B-Q4_K_M.gguf", scale);
        assert!(short.width < 100.0);
        assert!(medium.width > short.width && medium.width < 260.0);
        let pixels = medium.width * f64::from(scale);
        assert!((pixels - pixels.round()).abs() < 0.01);

        let long = "long-local-model-name-".repeat(20);
        let (clamped, send) = layout_label(&long, scale);
        assert!(clamped.width > medium.width);
        assert!(clamped.x + clamped.width <= send.x - 7.99);
        assert!(
            send.x + send.width <= viewport.width,
            "Send outside the window: {send:?}"
        );
    }
}

#[test]
fn conversation_stream_stops_and_reopens_with_draft_and_context() {
    let dir = std::env::temp_dir().join(format!("attune-conversation-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test directory");
    let path = dir.join("conversations.json");
    let server = TcpListener::bind("127.0.0.1:0").expect("chat server");
    let url = format!("http://{}", server.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let (mut models, route, _) = request(&server);
        assert_eq!(route, "/v1/models");
        reply(
            &mut models,
            "application/json",
            r#"{"data":[{"id":"test-model"}]}"#,
        );

        let (mut first, route, body) = request(&server);
        assert_eq!(route, "/v1/chat/completions");
        assert_eq!(body["messages"][0]["content"], "Xin chào\nAttune");
        first
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        first.write_all(delta("Partial reply").as_bytes()).unwrap();
        // No additional chunk or EOF from the server. Stop must close the socket.
        assert_eq!(first.read(&mut [0]).expect("client closed the stream"), 0);

        let (mut next, _, body) = request(&server);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["content"], "Partial reply");
        assert_eq!(messages[2]["content"], "Follow-up");
        let text = "A streamed reply with enough lines to scroll.\n".repeat(30);
        reply(
            &mut next,
            "text/event-stream",
            &format!("{}data: [DONE]\n\n", delta(&text)),
        );
    });

    let mut app = AttuneGuiApp::new();
    app.conversations.sessions = Sessions::open(Some(path.clone()));
    app.conversations.sessions.use_managed_server(Some(&url));
    let viewport = Size {
        width: 760.0,
        height: 480.0,
    };
    let mut harness = TestHarness::new(app, viewport);
    harness.click_node(NEW_CHAT);
    assert_eq!(harness.app().active_tab, Tab::Conversations);
    assert_eq!(harness.app().focused, Some(EDITOR));
    let initial = harness.semantics().unwrap();
    let editor = initial.find(EDITOR).unwrap().bounds;
    let send = initial.find(SEND).unwrap().bounds;
    assert!(editor.width > 250.0 && editor.y + editor.height < send.y);
    assert!(send.y + send.height < viewport.height);
    wait_until(
        &mut harness,
        |app| matches!(&app.conversations.sessions.model, Some(Ok(Some(model))) if model == "test-model"),
    );

    harness.send_ime_preedit("Xin");
    harness.press_key(Key::Enter);
    assert!(harness
        .app()
        .conversations
        .sessions
        .current()
        .messages
        .is_empty());
    harness.send_ime_commit("Xin chào");
    harness.press_key_with(
        Key::Enter,
        Modifiers {
            shift: true,
            ..Default::default()
        },
    );
    harness.send_ime_commit("Attune");
    harness.press_key(Key::Enter);
    assert_eq!(
        harness.semantics().unwrap().find(SEND).unwrap().label,
        "Stop"
    );
    wait_until(&mut harness, |app| {
        app.conversations.sessions.current().messages.len() == 2
    });

    harness.click_node(SEND);
    assert!(!harness.app().conversations.sessions.is_busy());
    assert_eq!(
        harness.app().conversations.sessions.current().status,
        "Response stopped."
    );
    harness.send_ime_commit("Follow-up");
    harness.click_node(NEW_CHAT);
    harness.send_ime_commit("Separate draft");
    harness.click_node(recent_id(0));
    assert_eq!(
        harness
            .semantics()
            .unwrap()
            .find(EDITOR)
            .unwrap()
            .text_value
            .as_deref(),
        Some("Follow-up")
    );

    harness.click_node(SEND);
    wait_until(&mut harness, |app| !app.conversations.sessions.is_busy());
    assert_eq!(
        harness
            .app()
            .conversations
            .sessions
            .current()
            .messages
            .len(),
        4
    );
    let tree = harness.semantics().unwrap();
    assert!(audit_semantics_tree(&tree).is_empty());
    let thumb = tree
        .nodes
        .iter()
        .find(|node| node.role == Role::ScrollBar)
        .unwrap();
    let point = Point {
        x: thumb.bounds.x + 5.0,
        y: thumb.bounds.y + 5.0,
    };
    assert_eq!(
        harness.app().cursor_for(Some(thumb.id), false),
        CursorIcon::Grab
    );
    harness.pointer_down(point);
    assert!(harness.is_pointer_captured());
    harness.move_pointer(Point {
        x: point.x + 180.0,
        y: 0.0,
    });
    assert_eq!(
        harness.app().cursor_for(Some(thumb.id), true),
        CursorIcon::Grabbing
    );
    harness.pointer_up(Point {
        x: point.x + 180.0,
        y: 0.0,
    });
    let tree = harness.semantics().unwrap();
    assert_eq!(tree.find(thumb.id).unwrap().value, Some(0.0));

    harness.click_node(ID_NAV_HARDWARE);
    assert_eq!(harness.app().active_tab, Tab::Hardware);
    harness.click_node(recent_id(0));
    assert_eq!(harness.app().active_tab, Tab::Conversations);
    let reopened = harness.semantics().unwrap();
    assert_eq!(
        reopened.find(recent_id(0)).unwrap().pressed,
        Some(CheckedState::Checked)
    );
    assert!(
        audit_semantics_tree(&reopened).is_empty(),
        "{:?}",
        reopened.audit()
    );
    drop(harness);
    worker.join().unwrap();

    let reopened = Sessions::open(Some(path));
    assert_eq!(reopened.entries[0].messages.len(), 4);
    assert_eq!(reopened.entries[0].messages[1].content, "Partial reply");
    assert_eq!(reopened.entries[1].draft, "Separate draft");
    std::fs::remove_dir_all(dir).unwrap();
}

fn wait_until(harness: &mut TestHarness<AttuneGuiApp>, done: impl Fn(&AttuneGuiApp) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(harness.app()) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for chat response"
        );
        thread::sleep(Duration::from_millis(5));
        harness.drain_wakeups();
    }
}

fn request(server: &TcpListener) -> (TcpStream, String, Value) {
    let (mut socket, _) = server.accept().unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    let mut reader = BufReader::new(&mut socket);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let route = line.split_whitespace().nth(1).unwrap().to_owned();
    let mut length = 0;
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut bytes = vec![0; length];
    reader.read_exact(&mut bytes).unwrap();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (socket, route, body)
}

fn reply(socket: &mut TcpStream, content_type: &str, body: &str) {
    write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
}

fn delta(content: &str) -> String {
    let json = serde_json::json!({ "choices": [{ "delta": { "content": content }}] });
    format!("data: {json}\n\n")
}
