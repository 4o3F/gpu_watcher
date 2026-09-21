//! HTTP fixtures bound only to loopback; never use an external Bark service.
#![allow(dead_code)] // Each integration-test binary uses a different fixture subset.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use gpu_watcher::config::Config;
use serde_json::Value;

#[derive(Clone)]
pub struct Reply {
    pub status: u16,
    pub body: String,
    pub delay: Duration,
    pub headers: String,
    pub disconnect: bool,
}

impl Default for Reply {
    fn default() -> Self {
        Self {
            status: 200,
            body: r#"{"code":200,"message":"success"}"#.into(),
            delay: Duration::ZERO,
            headers: String::new(),
            disconnect: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub headers: String,
    pub body: Value,
    pub at: Instant,
}

pub struct Server {
    pub url: String,
    requests: Arc<Mutex<Vec<Request>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Server {
    pub fn new(replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!(
            "http://{}/secret-device-key?group=fixture",
            listener.local_addr().unwrap()
        );
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let records = requests.clone();
        let stopping = stop.clone();
        let thread = thread::spawn(move || {
            let mut handlers = Vec::new();
            let mut replies = replies.into_iter();
            while !stopping.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let reply = replies.next().unwrap_or_default();
                        let records = records.clone();
                        let stopping = stopping.clone();
                        handlers.push(thread::spawn(move || {
                            respond(stream, reply, records, stopping)
                        }));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2))
                    }
                    Err(error) => panic!("local listener failed: {error}"),
                }
            }
            for handler in handlers {
                handler.join().unwrap();
            }
        });
        Self {
            url,
            requests,
            stop,
            thread: Some(thread),
        }
    }

    pub fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.take().unwrap().join().unwrap();
    }
}

fn respond(
    mut stream: TcpStream,
    reply: Reply,
    requests: Arc<Mutex<Vec<Request>>>,
    stop: Arc<AtomicBool>,
) {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut bytes = Vec::new();
    let (headers, length, offset) = loop {
        let mut buf = [0; 4096];
        let Ok(count) = stream.read(&mut buf) else {
            return;
        };
        if count == 0 {
            return;
        }
        bytes.extend_from_slice(&buf[..count]);
        assert!(bytes.len() < 128 * 1024);
        if let Some(offset) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            let headers = String::from_utf8(bytes[..offset].to_vec()).unwrap();
            let length: usize = headers
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().unwrap())
                })
                .unwrap();
            break (headers, length, offset + 4);
        }
    };
    while bytes.len() < offset + length {
        let mut buf = [0; 4096];
        let Ok(count) = stream.read(&mut buf) else {
            return;
        };
        if count == 0 {
            return;
        }
        bytes.extend_from_slice(&buf[..count]);
    }
    let body = serde_json::from_slice(&bytes[offset..offset + length]).unwrap();
    requests.lock().unwrap().push(Request {
        headers,
        body,
        at: Instant::now(),
    });
    if reply.disconnect {
        return;
    }
    // Delay the body after headers, exercising the complete-response deadline.
    if write!(stream, "HTTP/1.1 {} fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n", reply.status, reply.body.len(), reply.headers).is_err() {
        return;
    }
    let deadline = Instant::now() + reply.delay;
    while Instant::now() < deadline {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        thread::sleep(Duration::from_millis(2));
    }
    let _ = stream.write_all(reply.body.as_bytes());
}

pub fn config(urls: &[&str], grace: f64) -> Config {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("settings.toml");
    let endpoints = serde_json::to_string(urls).unwrap();
    std::fs::write(&path, format!("[gpu]\ncount=2\nmin_free_memory_mib=20\n[notifications]\nbark_urls={endpoints}\nshutdown_grace_secs={grace}\n")).unwrap();
    Config::load(&path).unwrap()
}

pub fn events(server: &Server) -> Vec<String> {
    server
        .requests()
        .into_iter()
        .map(|request| {
            request.body["body"]
                .as_str()
                .unwrap()
                .lines()
                .next()
                .unwrap()
                .strip_prefix("event: ")
                .unwrap()
                .to_owned()
        })
        .collect()
}
