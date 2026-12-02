//! End-to-end runner tests against a std `TcpListener` stub.
//!
//! The stub answers sequential complete requests with canned JSON, in the
//! style of `crates/attune-serve/tests/chat.rs`. No llama-server is launched.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use attune_eval::{gsm8k, mmlu_pro, run_eval, Benchmark, EvalOptions, RunMeta, Size};
use attune_serve::{ChatClient, Thinking};

#[derive(Clone)]
struct Reply {
    status: u16,
    content: String,
    reasoning: String,
    tokens: u64,
    rate: f64,
}

impl Reply {
    fn ok(content: impl Into<String>) -> Self {
        Self {
            status: 200,
            content: content.into(),
            reasoning: String::new(),
            tokens: 3,
            rate: 10.0,
        }
    }

    fn error() -> Self {
        Self {
            status: 500,
            content: String::new(),
            reasoning: String::new(),
            tokens: 0,
            rate: 0.0,
        }
    }
}

struct Stub {
    url: String,
    served: Arc<AtomicUsize>,
    requests: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl Stub {
    fn start(replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        listener.set_nonblocking(true).expect("nonblocking stub");
        let addr = listener.local_addr().expect("stub addr");
        let stop = Arc::new(AtomicBool::new(false));
        let served = Arc::new(AtomicUsize::new(0));
        let requests = Arc::new(Mutex::new(Vec::new()));

        let stop_thread = Arc::clone(&stop);
        let served_thread = Arc::clone(&served);
        let requests_thread = Arc::clone(&requests);
        let handle = thread::spawn(move || {
            let mut index = 0;
            while !stop_thread.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream
                            .set_nonblocking(false)
                            .expect("accepted socket is blocking");
                        let request = read_request(&mut stream);
                        requests_thread.lock().expect("request log").push(request);
                        let reply = replies
                            .get(index)
                            .cloned()
                            .unwrap_or_else(|| Reply::ok("The answer is 0."));
                        index += 1;
                        served_thread.store(index, Ordering::Release);
                        write_response(&mut stream, &reply);
                    }
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });

        Stub {
            url: format!("http://{addr}"),
            served,
            requests,
            stop,
            handle,
        }
    }

    fn served(&self) -> usize {
        self.served.load(Ordering::Acquire)
    }

    fn request_bodies(&self) -> Vec<serde_json::Value> {
        self.requests
            .lock()
            .expect("request log")
            .iter()
            .map(|request| {
                let (_, body) = request.split_once("\r\n\r\n").expect("request headers");
                serde_json::from_str(body.trim()).expect("request body is JSON")
            })
            .collect()
    }

    fn finish(self) {
        self.stop.store(true, Ordering::Release);
        self.handle.join().expect("stub thread");
    }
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

fn write_response(stream: &mut TcpStream, reply: &Reply) {
    let body = if reply.status == 200 {
        serde_json::json!({
            "choices": [{
                "message": {
                    "content": reply.content,
                    "reasoning_content": reply.reasoning,
                }
            }],
            "timings": {
                "predicted_n": reply.tokens,
                "predicted_per_second": reply.rate,
            }
        })
        .to_string()
    } else {
        serde_json::json!({"error": "stub failure"}).to_string()
    };
    let reason = if reply.status == 200 {
        "OK"
    } else {
        "Internal Server Error"
    };
    let response = format!(
        "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        reply.status,
        body.len()
    );
    stream
        .write_all(response.as_bytes())
        .expect("write response");
    stream.flush().expect("flush response");
}

fn meta() -> RunMeta {
    RunMeta {
        profile_name: "test-profile".to_string(),
        model_file: "test.gguf".to_string(),
        quant: "q4_k_m".to_string(),
        params: Some(8_000_000_000),
        llama_tag: Some("b12845".to_string()),
        device: "CPU".to_string(),
    }
}

fn client(stub: &Stub, thinking: Thinking) -> ChatClient {
    ChatClient::new(stub.url.clone(), None, None).with_thinking(thinking)
}

#[test]
fn canned_replies_produce_the_expected_accuracy() {
    let mmlu = mmlu_pro(Size::Quick).expect("mmlu data");
    let gsm = gsm8k(Size::Quick).expect("gsm data");
    let mut replies = Vec::new();
    for (index, item) in mmlu.iter().enumerate() {
        replies.push(if index < 2 {
            Reply::ok(item.answer.clone())
        } else {
            Reply::ok("Z")
        });
    }
    for (index, item) in gsm.iter().enumerate() {
        replies.push(if index < 1 {
            Reply::ok(format!("The answer is {}.", item.answer))
        } else {
            Reply::ok("The answer is -999999.")
        });
    }
    let total = replies.len();
    let stub = Stub::start(replies);
    let client = client(&stub, Thinking::Off);
    let opts = EvalOptions {
        size: Size::Quick,
        thinking: false,
        only: vec![Benchmark::MmluPro, Benchmark::Gsm8k],
    };
    let stop = AtomicBool::new(false);

    let result = run_eval(&client, &opts, meta(), &stop, &mut |_progress| {});

    assert!(!result.partial);
    assert!(!result.thinking_observed);
    assert_eq!(result.schema, "attune-eval-result/1");
    assert_eq!(result.eval_version, "attune-eval/1");
    assert_eq!(result.size, Size::Quick);
    assert_eq!(result.meta, meta());

    assert_eq!(result.benchmarks.len(), 2);
    let mmlu_result = &result.benchmarks[0];
    assert_eq!(mmlu_result.benchmark, Benchmark::MmluPro);
    assert_eq!(mmlu_result.n, 50);
    assert_eq!(mmlu_result.correct, 2);
    assert!((mmlu_result.accuracy - 4.0).abs() < 1e-9);
    assert_eq!(mmlu_result.questions.len(), 50);
    assert!(mmlu_result.questions[0].correct);
    assert!(mmlu_result.questions[1].correct);
    assert!(!mmlu_result.questions[2].correct);

    let gsm_result = &result.benchmarks[1];
    assert_eq!(gsm_result.benchmark, Benchmark::Gsm8k);
    assert_eq!(gsm_result.n, 25);
    assert_eq!(gsm_result.correct, 1);
    assert!((gsm_result.accuracy - 4.0).abs() < 1e-9);
    assert!((gsm_result.mean_tokens - 3.0).abs() < 1e-9);
    assert!((gsm_result.tokens_per_s - 10.0).abs() < 1e-9);

    assert_eq!(stub.served(), total);

    let bodies = stub.request_bodies();
    let first = &bodies[0];
    assert_eq!(first["stream"], false, "{first}");
    assert_eq!(first["max_tokens"], 16, "{first}");
    assert_eq!(first["temperature"], 0, "{first}");
    assert_eq!(first["top_k"], 1, "{first}");
    assert_eq!(first["seed"], 0, "{first}");
    assert_eq!(
        first.pointer("/messages/0/role").and_then(|v| v.as_str()),
        Some("user"),
        "{first}"
    );
    assert_eq!(bodies[50]["max_tokens"], 512, "{}", bodies[50]);

    let dir = std::env::temp_dir().join(format!("attune-eval-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("result dir");
    let path = attune_eval::save_result(&dir, &result).expect("save result");
    assert!(path.is_file(), "result file was not written");
    let loaded = attune_eval::load_results(&dir).expect("load result");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].benchmarks[0].correct, 2);
    let _ = std::fs::remove_dir_all(&dir);

    stub.finish();
}

#[test]
fn stop_after_the_first_question_returns_a_partial_result() {
    let mmlu = mmlu_pro(Size::Quick).expect("mmlu data");
    let replies = mmlu
        .iter()
        .enumerate()
        .map(|(index, item)| {
            if index < 1 {
                Reply::ok(item.answer.clone())
            } else {
                Reply::ok("Z")
            }
        })
        .collect();
    let stub = Stub::start(replies);
    let client = client(&stub, Thinking::Off);
    let opts = EvalOptions {
        size: Size::Quick,
        thinking: false,
        only: vec![Benchmark::MmluPro],
    };
    let stop = AtomicBool::new(false);

    let result = run_eval(&client, &opts, meta(), &stop, &mut |progress| {
        if progress.done == 1 {
            stop.store(true, Ordering::Release);
        }
    });

    assert!(result.partial);
    assert_eq!(result.benchmarks.len(), 1);
    let bench = &result.benchmarks[0];
    assert_eq!(bench.n, 1);
    assert_eq!(bench.correct, 1);
    assert_eq!(bench.questions.len(), 1);
    stub.finish();
}

#[test]
fn reasoning_text_sets_thinking_observed() {
    let mmlu = mmlu_pro(Size::Quick).expect("mmlu data");
    let replies = mmlu
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let mut reply = if index < 1 {
                Reply::ok(item.answer.clone())
            } else {
                Reply::ok("Z")
            };
            if index == 0 {
                reply.reasoning = "let me think".to_string();
            }
            reply
        })
        .collect();
    let stub = Stub::start(replies);
    let client = client(&stub, Thinking::Off);
    let opts = EvalOptions {
        size: Size::Quick,
        thinking: false,
        only: vec![Benchmark::MmluPro],
    };
    let stop = AtomicBool::new(false);

    let result = run_eval(&client, &opts, meta(), &stop, &mut |_progress| {});

    assert!(!result.thinking_requested);
    assert!(result.thinking_observed);
    stub.finish();
}

#[test]
fn ten_consecutive_errors_abort_the_run() {
    let replies = (0..10).map(|_| Reply::error()).collect();
    let stub = Stub::start(replies);
    let client = client(&stub, Thinking::Off);
    let opts = EvalOptions {
        size: Size::Quick,
        thinking: false,
        only: vec![Benchmark::MmluPro],
    };
    let stop = AtomicBool::new(false);

    let result = run_eval(&client, &opts, meta(), &stop, &mut |_progress| {});

    assert!(result.partial);
    assert_eq!(result.benchmarks.len(), 1);
    let bench = &result.benchmarks[0];
    assert_eq!(bench.n, 10);
    assert_eq!(bench.correct, 0);
    assert_eq!(stub.served(), 10);
    stub.finish();
}

#[test]
fn a_completed_benchmark_finishes_before_the_next_one_starts() {
    let gsm = gsm8k(Size::Quick).expect("gsm data");
    let replies = gsm
        .iter()
        .map(|item| Reply::ok(format!("The answer is {}.", item.answer)))
        .collect();
    let stub = Stub::start(replies);
    let client = client(&stub, Thinking::Off);
    let opts = EvalOptions {
        size: Size::Quick,
        thinking: false,
        only: vec![Benchmark::Gsm8k],
    };
    let stop = AtomicBool::new(false);
    let mut last = None;

    let result = run_eval(&client, &opts, meta(), &stop, &mut |progress| {
        last = Some(progress);
    });

    assert!(!result.partial);
    assert_eq!(result.benchmarks[0].correct, 25);
    let last = last.expect("progress was reported");
    assert_eq!(last.done, 25);
    assert_eq!(last.total, 25);
    assert_eq!(last.correct, 25);
    stub.finish();
}
