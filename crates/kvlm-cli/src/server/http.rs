//! The little HTTP that the server needs: one request per connection.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
};

const MAX_HEAD: u64 = 64 << 10;
const MAX_BODY: usize = 16 << 20;

pub struct Request {
    pub method: String,
    pub path: String,
    host: String,
    origin: Option<String>,
    /// Headers a browser asks to use before its real request.
    wanted: String,
    pub body: Vec<u8>,
}

impl Request {
    pub fn read(mut stream: &TcpStream) -> Result<Self> {
        let mut r = BufReader::new(stream);
        let mut head = r.by_ref().take(MAX_HEAD);
        let mut line = String::new();
        head.read_line(&mut line)?;
        let mut words = line.split_whitespace();
        let method = words.next().unwrap_or("").to_owned();
        let target = words.next().unwrap_or("");
        let path = target.split('?').next().unwrap_or("").to_owned();
        let mut q = Self { method, path, host: String::new(), origin: None, wanted: String::new(), body: vec![] };
        let (mut length, mut chunked, mut waits) = (0usize, false, false);
        loop {
            line.clear();
            ensure!(head.read_line(&mut line)? > 0, "the request headers are incomplete");
            let Some((name, value)) = line.trim_end().split_once(':') else { break };
            let value = value.trim();
            match name.to_ascii_lowercase().as_str() {
                "host" => q.host = value.to_owned(),
                "origin" => q.origin = Some(value.to_owned()),
                "access-control-request-headers" => q.wanted = value.to_owned(),
                "content-length" => length = value.parse().context("the Content-Length is not a number")?,
                "transfer-encoding" => chunked = value.eq_ignore_ascii_case("chunked"),
                "expect" => waits = value.eq_ignore_ascii_case("100-continue"),
                _ => {}
            }
        }
        if waits {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        if chunked {
            q.body = read_chunks(&mut r)?;
        } else {
            ensure!(length <= MAX_BODY, "the request is too large");
            q.body = vec![0; length];
            r.read_exact(&mut q.body)?;
        }
        Ok(q)
    }

    /// Headers that let the page which sent this request read the answer. Fails for requests
    /// that did not come from this computer, or that come from a website.
    pub fn check_local(&self) -> Result<String> {
        ensure!(is_local(&self.host), "only programs on this computer may use KVLM");
        let Some(o) = &self.origin else { return Ok(String::new()) };
        // The last three belong to desktop programs. A website cannot have such an origin.
        let page = o.strip_prefix("http://").or(o.strip_prefix("https://")).is_some_and(is_local);
        let program = ["app://", "tauri://", "vscode-webview://"].iter().any(|p| o.starts_with(p));
        ensure!(page || program, "websites may not use KVLM");
        let mut h = format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n");
        if !self.wanted.is_empty() {
            h += &format!("Access-Control-Allow-Headers: {}\r\n", self.wanted);
            h += "Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n";
        }
        Ok(h)
    }
}

fn read_chunks(r: &mut impl BufRead) -> Result<Vec<u8>> {
    let mut body = vec![];
    loop {
        let mut line = String::new();
        r.by_ref().take(1024).read_line(&mut line)?;
        let size = line.trim().split(';').next().unwrap_or("");
        let size = usize::from_str_radix(size, 16).context("a chunk of the request has no size")?;
        ensure!(size <= MAX_BODY - body.len(), "the request is too large");
        let start = body.len();
        body.resize(start + size, 0);
        r.read_exact(&mut body[start..])?;
        // Every chunk ends with an empty line. After the last one, optional trailers come first.
        loop {
            line.clear();
            if r.by_ref().take(1024).read_line(&mut line)? == 0 {
                bail!("the request is incomplete");
            }
            if line.trim().is_empty() {
                break;
            }
            ensure!(size == 0, "a chunk of the request is longer than announced");
        }
        if size == 0 {
            return Ok(body);
        }
    }
}

/// `localhost`, `127.0.0.1` or `[::1]`, with or without a port.
fn is_local(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    matches!(name, "localhost" | "127.0.0.1" | "[::1]")
}

/// The answering side of a connection.
pub struct Reply {
    stream: TcpStream,
    /// Extra headers from [`Request::check_local`].
    pub headers: String,
    /// A HEAD request gets the headers only.
    pub head_only: bool,
    /// 0 until something was sent.
    pub status: u16,
}

impl Reply {
    pub fn new(stream: TcpStream) -> Self {
        Self { stream, headers: String::new(), head_only: false, status: 0 }
    }

    fn start(&mut self, status: u16, kind: &str, length: Option<usize>) -> Result<()> {
        self.status = status;
        let reason = match status {
            200 => "OK",
            204 => "No Content",
            400 => "Bad Request",
            403 => "Forbidden",
            404 => "Not Found",
            _ => "Internal Server Error",
        };
        let length = length.map(|n| format!("Content-Length: {n}\r\n")).unwrap_or_default();
        let extra = &self.headers;
        write!(self.stream, "HTTP/1.1 {status} {reason}\r\n{extra}Content-Type: {kind}\r\n{length}Connection: close\r\n\r\n")?;
        Ok(())
    }

    pub fn text(&mut self, status: u16, kind: &str, body: &str) -> Result<()> {
        self.start(status, kind, Some(body.len()))?;
        if !self.head_only {
            self.stream.write_all(body.as_bytes())?;
        }
        Ok(())
    }

    pub fn json(&mut self, status: u16, body: &Value) -> Result<()> {
        self.text(status, "application/json; charset=utf-8", &body.to_string())
    }

    /// Send one piece of a streamed answer, with the headers before the first.
    pub fn piece(&mut self, kind: &str, piece: &str) -> Result<()> {
        if self.status == 0 {
            self.start(200, kind, None)?;
        }
        self.stream.write_all(piece.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_local_names_pass() {
        for ok in ["localhost", "localhost:8080", "127.0.0.1:1", "[::1]:8080", "[::1]"] {
            assert!(is_local(ok), "{ok}");
        }
        for bad in ["", "example.com", "localhost.example.com:80", "127.0.0.1.example.com", "192.168.1.5:8080"] {
            assert!(!is_local(bad), "{bad}");
        }
    }

    #[test]
    fn chunked_bodies_are_joined() {
        let read = |s: &str| read_chunks(&mut s.as_bytes());
        assert_eq!(read("4\r\n{\"a\"\r\n3;x=1\r\n:1}\r\n0\r\n\r\n").unwrap(), b"{\"a\":1}");
        assert!(read("4\r\nab").is_err());
        assert!(read("2\r\nabcd\r\n0\r\n\r\n").is_err());
        assert!(read("fffffffffffffff\r\n").is_err());
        assert!(read("").is_err());
    }
}
