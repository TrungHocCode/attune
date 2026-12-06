use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use uicraft::prelude::*;

use super::{AttuneGuiApp, Tab, ID_NAV_HARDWARE};
use crate::conversation_sessions::{Conversation, Sessions};
use crate::conversations_view::{
    compact_tokens, context_level, delete_id, recent_id, ContextLevel, BANNER, BANNER_FORGET,
    BANNER_SUMMARIZE, BANNER_TEXT, DELETE_DIALOG, DELETE_DIALOG_TITLE, DIALOG_CANCEL,
    DIALOG_DELETE, EDITOR, MENU_DELETE, METER, MODEL, NEW_CHAT, SEND, SUMMARY_NOTE, SUMMARY_TEXT,
};

fn conversation(text: &str) -> Conversation {
    Conversation {
        messages: vec![attune_serve::Message {
            role: "user".into(),
            content: text.into(),
        }],
        ..Conversation::default()
    }
}

fn chat_harness() -> TestHarness<AttuneGuiApp> {
    let mut app = AttuneGuiApp::new();
    let mut sessions = Sessions::local();
    sessions.entries = vec![conversation("First chat"), conversation("Second chat")];
    sessions.active = 0;
    app.conversations.sessions = sessions;
    TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    )
}

fn open_delete_dialog(harness: &mut TestHarness<AttuneGuiApp>) {
    harness.click_node(delete_id(0));
    harness.click_node(MENU_DELETE);
}

#[test]
fn more_options_opens_the_chat_menu_and_escape_closes_it() {
    let mut harness = chat_harness();
    let tree = harness.semantics().expect("chat sidebar");
    assert_eq!(
        tree.find(delete_id(0)).expect("more button").label,
        "More options for First chat"
    );

    harness.click_node(delete_id(0));
    let tree = harness.semantics().expect("chat menu");
    assert_eq!(tree.find(MENU_DELETE).expect("menu item").label, "Delete");
    assert_eq!(tree.focused, Some(MENU_DELETE));

    harness.press_key(Key::Escape);
    let tree = harness.semantics().expect("closed menu");
    assert!(tree.find(MENU_DELETE).is_none());
    assert_eq!(tree.focused, Some(delete_id(0)));
}

#[test]
fn delete_in_the_menu_opens_the_confirmation_dialog() {
    let mut harness = chat_harness();
    open_delete_dialog(&mut harness);

    let tree = harness.semantics().expect("delete dialog");
    assert_eq!(
        tree.find(DELETE_DIALOG_TITLE).expect("dialog title").label,
        "Delete chat?"
    );
    let body = tree
        .nodes
        .iter()
        .find(|node| node.label.starts_with("This will permanently delete"))
        .expect("dialog body");
    assert!(body.label.contains("First chat"));
    assert_eq!(tree.find(DELETE_DIALOG).expect("dialog").role, Role::Dialog);
    assert!(tree.find(DELETE_DIALOG).expect("dialog").modal);
    assert_eq!(tree.focused, Some(DIALOG_CANCEL));
}

#[test]
fn delete_dialog_is_painted_in_the_chat_overlay_tree() {
    let mut harness = chat_harness();
    open_delete_dialog(&mut harness);

    let app = harness.app();
    assert!(
        app.chat_overlay.bounds_of(DELETE_DIALOG).is_some(),
        "dialog should live in the overlay tree"
    );
    assert!(
        app.tree.bounds_of(DELETE_DIALOG).is_none(),
        "dialog must not be painted under the transcript"
    );
}

#[test]
fn cancel_or_escape_leaves_the_chat_intact() {
    let mut harness = chat_harness();
    open_delete_dialog(&mut harness);
    harness.click_node(DIALOG_CANCEL);
    assert_eq!(harness.app().conversations.sessions.entries.len(), 2);
    assert!(harness
        .semantics()
        .expect("closed dialog")
        .find(DELETE_DIALOG)
        .is_none());

    open_delete_dialog(&mut harness);
    harness.press_key(Key::Escape);
    assert_eq!(harness.app().conversations.sessions.entries.len(), 2);
    assert!(harness
        .semantics()
        .expect("closed dialog")
        .find(DELETE_DIALOG)
        .is_none());
}

#[test]
fn delete_in_the_dialog_removes_the_chat() {
    let mut harness = chat_harness();
    open_delete_dialog(&mut harness);
    harness.click_node(DIALOG_DELETE);

    let sessions = &harness.app().conversations.sessions;
    assert_eq!(sessions.entries.len(), 1);
    assert_eq!(sessions.entries[0].title(), "Second chat");
    assert_eq!(sessions.active, 0);
    assert_eq!(harness.app().focused, Some(EDITOR));
    assert!(harness
        .semantics()
        .expect("closed dialog")
        .find(DELETE_DIALOG)
        .is_none());
}

#[test]
fn focus_stays_trapped_in_the_delete_dialog() {
    let mut harness = chat_harness();
    open_delete_dialog(&mut harness);
    assert_eq!(
        harness.semantics().expect("dialog").focused,
        Some(DIALOG_CANCEL)
    );

    harness.press_key(Key::Tab);
    assert_eq!(
        harness.semantics().expect("dialog").focused,
        Some(DIALOG_DELETE)
    );
    harness.press_key(Key::Tab);
    assert_eq!(
        harness.semantics().expect("dialog").focused,
        Some(DIALOG_CANCEL)
    );
    harness.press_key_with(
        Key::Tab,
        Modifiers {
            shift: true,
            ..Default::default()
        },
    );
    assert_eq!(
        harness.semantics().expect("dialog").focused,
        Some(DIALOG_DELETE)
    );
    assert!(harness.app().conversations.dialog_is_open());
    assert_eq!(harness.app().conversations.sessions.entries.len(), 2);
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

#[test]
fn the_composer_meter_shows_usage_and_thresholds() {
    assert_eq!(compact_tokens(1_600), "1.6k");
    assert_eq!(compact_tokens(2_048), "2k");
    assert_eq!(compact_tokens(16_384), "16k");
    assert_eq!(context_level(1_638, 2_048), ContextLevel::Normal);
    assert_eq!(context_level(1_639, 2_048), ContextLevel::Warning);
    assert_eq!(context_level(1_945, 2_048), ContextLevel::Warning);
    assert_eq!(context_level(1_946, 2_048), ContextLevel::Full);

    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut sessions = Sessions::local();
    let mut chat = context_conversation();
    chat.usage = vec![0, 800, 0, 1_596];
    sessions.entries = vec![chat];
    sessions.active = 0;
    sessions.context_window = Some(2_048);
    app.conversations.sessions = sessions;
    let harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );
    let tree = harness.semantics().expect("conversation layout");
    let meter = tree.find(METER).expect("context meter");
    assert_eq!(meter.label, "Context 1.6 thousand of 2 thousand tokens");
    assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
}

#[test]
fn a_context_error_replaces_the_error_with_the_banner() {
    let server = TcpListener::bind("127.0.0.1:0").expect("chat server");
    let url = format!("http://{}", server.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let (mut socket, route, _) = request(&server);
        assert_eq!(route, "/v1/chat/completions");
        let body = r#"{"error":{"code":400,"message":"the request exceeds the available context size","type":"exceed_context_size_error"}}"#;
        write!(
            socket,
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    });

    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut sessions = Sessions::local();
    sessions.context_window = Some(2_048);
    sessions.use_managed_server(Some(&url));
    sessions.model = Some(Ok(Some("test-model".into())));
    app.conversations.sessions = sessions;
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );
    harness.click_node(EDITOR);
    harness.send_ime_commit("A question that no longer fits");
    harness.press_key(Key::Enter);
    wait_until(&mut harness, |app| !app.conversations.sessions.is_busy());

    let tree = harness.semantics().expect("conversation layout");
    assert_eq!(tree.find(BANNER).expect("banner").role, Role::Alert);
    assert!(tree
        .find(BANNER_TEXT)
        .expect("banner text")
        .label
        .contains("(2k tokens)"));
    assert!(tree
        .nodes
        .iter()
        .any(|node| node.label == "Re-tune this profile to get a larger window."));
    assert_eq!(
        tree.find(BANNER_FORGET).expect("forget button").role,
        Role::Button
    );
    assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
    worker.join().unwrap();
}

#[test]
fn continue_forgetting_the_oldest_sends_only_the_tail() {
    let server = TcpListener::bind("127.0.0.1:0").expect("chat server");
    let url = format!("http://{}", server.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let (mut socket, route, body) = request(&server);
        assert_eq!(route, "/v1/chat/completions");
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["content"], "Second question");
        assert_eq!(messages[1]["content"], "Second answer");
        assert_eq!(messages[2]["content"], "A follow-up");
        reply(
            &mut socket,
            "text/event-stream",
            &format!("{}data: [DONE]\n\n", delta("Fine")),
        );
    });

    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut sessions = Sessions::local();
    sessions.entries = vec![context_conversation()];
    sessions.active = 0;
    sessions.context_window = Some(2_048);
    sessions.use_managed_server(Some(&url));
    sessions.model = Some(Ok(Some("test-model".into())));
    app.conversations.sessions = sessions;
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );

    harness.click_node(BANNER_FORGET);
    assert_eq!(
        harness.app().conversations.sessions.current().context_start,
        2
    );
    let tree = harness.semantics().expect("forgotten conversation");
    assert!(tree.find(BANNER).is_none());

    harness.click_node(EDITOR);
    harness.send_ime_commit("A follow-up");
    harness.press_key(Key::Enter);
    wait_until(&mut harness, |app| !app.conversations.sessions.is_busy());
    assert_eq!(
        harness
            .app()
            .conversations
            .sessions
            .current()
            .messages
            .len(),
        6
    );
    worker.join().unwrap();
}

#[test]
fn summarize_stores_the_summary_and_sends_it_as_a_system_message() {
    let server = TcpListener::bind("127.0.0.1:0").expect("chat server");
    let url = format!("http://{}", server.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let (mut summary, route, body) = request(&server);
        assert_eq!(route, "/v1/chat/completions");
        assert_eq!(body["stream"], false);
        let messages = body["messages"].as_array().unwrap();
        assert!(messages.last().unwrap()["content"]
            .as_str()
            .unwrap()
            .starts_with("Summarize the conversation so far"));
        reply(
            &mut summary,
            "application/json",
            r#"{"choices":[{"message":{"content":"Short summary."}}]}"#,
        );

        let (mut chat, _, body) = request(&server);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(
            messages[0]["content"],
            "Summary of earlier conversation: Short summary."
        );
        assert_eq!(messages[1]["content"], "A follow-up");
        reply(
            &mut chat,
            "text/event-stream",
            &format!("{}data: [DONE]\n\n", delta("Fine")),
        );
    });

    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut sessions = Sessions::local();
    sessions.entries = vec![context_conversation()];
    sessions.active = 0;
    sessions.context_window = Some(2_048);
    sessions.use_managed_server(Some(&url));
    sessions.model = Some(Ok(Some("test-model".into())));
    app.conversations.sessions = sessions;
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );

    harness.click_node(BANNER_SUMMARIZE);
    wait_until(&mut harness, |app| {
        !app.conversations.sessions.is_busy()
            && app.conversations.sessions.current().summary == "Short summary."
    });
    let current = harness.app().conversations.sessions.current();
    assert_eq!(current.context_start, current.messages.len());
    let tree = harness.semantics().expect("summary note");
    let note = tree.find(SUMMARY_NOTE).expect("summary note button");
    assert_eq!(note.label, "Summary of earlier conversation");
    harness.click_node(SUMMARY_NOTE);
    let tree = harness.semantics().expect("expanded summary");
    assert_eq!(
        tree.find(SUMMARY_TEXT).expect("summary text").label,
        "Short summary."
    );

    harness.click_node(EDITOR);
    harness.send_ime_commit("A follow-up");
    harness.press_key(Key::Enter);
    wait_until(&mut harness, |app| !app.conversations.sessions.is_busy());
    worker.join().unwrap();
}

#[test]
fn assistant_markdown_is_painted_as_rich_text() {
    let mut harness = transcript_harness(vec![
        attune_serve::Message {
            role: "user".into(),
            content: "Question".into(),
        },
        attune_serve::Message {
            role: "assistant".into(),
            content: "# Title\n\n**bold** text".into(),
        },
    ]);
    let scene = harness
        .paint_window_scene(WindowId::PRIMARY)
        .expect("scene");
    let mut found_bold = false;
    for command in scene.commands() {
        match command {
            DrawCmd::DrawRichText { runs, .. } => {
                for run in runs {
                    assert!(!run.text.contains("**"), "raw markdown leaked into {run:?}");
                    if run.text == "bold" {
                        assert!(run.style.effective_weight() >= 600);
                        found_bold = true;
                    }
                }
            }
            DrawCmd::DrawText { text, .. } => {
                assert!(!text.contains("**"), "raw markdown leaked into {text:?}");
            }
            _ => {}
        }
    }
    assert!(found_bold, "bold markdown run was not painted");
}

#[test]
fn streaming_markdown_tail_is_tidied_before_it_is_painted() {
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

        let (mut chat, route, _) = request(&server);
        assert_eq!(route, "/v1/chat/completions");
        chat.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
        chat.write_all(delta("**bo").as_bytes()).unwrap();
        // Hold the stream open until the test stops the reply.
        let _ = chat.read(&mut [0]);
    });

    let mut app = AttuneGuiApp::new();
    app.conversations.sessions = Sessions::local();
    app.conversations.sessions.use_managed_server(Some(&url));
    let mut harness = TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    );
    // Entering the tab probes the managed server for its model id.
    harness.click_node(NEW_CHAT);
    wait_until(
        &mut harness,
        |app| matches!(&app.conversations.sessions.model, Some(Ok(Some(model))) if model == "test-model"),
    );
    harness.click_node(EDITOR);
    harness.send_ime_commit("Hi");
    harness.press_key(Key::Enter);
    wait_until(&mut harness, |app| {
        app.conversations
            .sessions
            .current()
            .messages
            .last()
            .is_some_and(|message| message.content == "**bo")
    });
    assert!(harness.app().conversations.sessions.is_busy());

    let scene = harness
        .paint_window_scene(WindowId::PRIMARY)
        .expect("scene");
    let mut found_bold = false;
    for command in scene.commands() {
        match command {
            DrawCmd::DrawRichText { runs, .. } => {
                for run in runs {
                    assert!(!run.text.contains("**"), "raw markdown leaked into {run:?}");
                    if run.text == "bo" {
                        assert!(run.style.effective_weight() >= 600);
                        found_bold = true;
                    }
                }
            }
            DrawCmd::DrawText { text, .. } => {
                assert!(!text.contains("**"), "raw markdown leaked into {text:?}");
            }
            _ => {}
        }
    }
    assert!(found_bold, "the streamed bold tail was not painted");

    harness.click_node(SEND);
    drop(harness);
    worker.join().unwrap();
}

#[test]
fn user_messages_are_still_painted_literally() {
    let mut harness = transcript_harness(vec![attune_serve::Message {
        role: "user".into(),
        content: "**x**".into(),
    }]);
    let scene = harness
        .paint_window_scene(WindowId::PRIMARY)
        .expect("scene");
    let drawn = scene
        .commands()
        .iter()
        .any(|command| matches!(command, DrawCmd::DrawText { text, .. } if text == "**x**"));
    assert!(drawn, "user message should keep its literal text");
}

fn transcript_harness(messages: Vec<attune_serve::Message>) -> TestHarness<AttuneGuiApp> {
    let mut app = AttuneGuiApp::new();
    app.set_active_tab(Tab::Conversations);
    let mut sessions = Sessions::local();
    sessions.entries = vec![Conversation {
        messages,
        ..Conversation::default()
    }];
    sessions.active = 0;
    app.conversations.sessions = sessions;
    TestHarness::new(
        app,
        Size {
            width: 760.0,
            height: 480.0,
        },
    )
}

fn context_conversation() -> Conversation {
    let messages = [
        ("First question", "First answer"),
        ("Second question", "Second answer"),
    ]
    .into_iter()
    .flat_map(|(user, assistant)| {
        [
            attune_serve::Message {
                role: "user".into(),
                content: user.into(),
            },
            attune_serve::Message {
                role: "assistant".into(),
                content: assistant.into(),
            },
        ]
    })
    .collect();
    Conversation {
        messages,
        usage: vec![0, 1_000, 0, 2_000],
        ..Conversation::default()
    }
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
