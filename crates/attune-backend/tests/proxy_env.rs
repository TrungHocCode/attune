//! A user's HTTP(S)_PROXY must not route the localhost health check through a
//! proxy. A child test process starts with the proxy settings.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::time::Duration;

use attune_backend::health_wait;

#[test]
fn health_check_ignores_proxy_env_vars() {
    const CHILD: &str = "ATTUNE_TEST_HEALTH_PROXY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut child = Command::new(std::env::current_exe().expect("test binary"));
        child
            .args(["--exact", "health_check_ignores_proxy_env_vars"])
            .env(CHILD, "1")
            .env_remove("NO_PROXY")
            .env_remove("no_proxy");
        for var in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            child.env(var, "http://127.0.0.1:9");
        }
        let output = child.output().expect("run health check in a child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}/health", listener.local_addr().expect("addr"));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let body = br#"{"status":"ok"}"#;
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .as_bytes(),
            );
            let _ = stream.write_all(body);
        }
    });
    health_wait(&url, Duration::from_secs(5)).expect("healthy despite proxy env");
}
