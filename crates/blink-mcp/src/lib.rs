//! Minimal MCP (Model Context Protocol) client over stdio — powers the
//! Excalidraw / browser integrations (§ functional scope). Line-delimited
//! JSON-RPC 2.0, the 2024-11-05 stdio transport: `initialize` →
//! `notifications/initialized` → `tools/list` / `tools/call`.
//!
//! The protocol logic is transport-generic and tested against an in-memory
//! fake server; the process transport is a thin wrapper.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum McpError {
    #[error("mcp io error: {0}")]
    Io(String),
    #[error("mcp protocol error: {0}")]
    Protocol(String),
    #[error("mcp server error ({code}): {message}")]
    Server { code: i64, message: String },
}

pub type McpResult<T> = Result<T, McpError>;

/// Transport abstraction (child stdio in production, duplex in tests).
pub trait Transport: Send {
    fn send_line(&mut self, line: &str) -> McpResult<()>;
    fn read_line(&mut self) -> McpResult<String>;
}

pub struct ProcessTransport {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

impl ProcessTransport {
    /// Spawn an MCP server, e.g. `("npx", ["-y", "@modelcontextprotocol/server-excalidraw"])`.
    pub fn spawn(program: &str, args: &[&str]) -> McpResult<Self> {
        let mut child = std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| McpError::Io(format!("spawn {program}: {e}")))?;
        let stdin = child.stdin.take().ok_or_else(|| McpError::Io("no stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| McpError::Io("no stdout".into()))?;
        Ok(Self { child, stdin, stdout: std::io::BufReader::new(stdout) })
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Transport for ProcessTransport {
    fn send_line(&mut self, line: &str) -> McpResult<()> {
        writeln!(self.stdin, "{line}").map_err(|e| McpError::Io(e.to_string()))?;
        self.stdin.flush().map_err(|e| McpError::Io(e.to_string()))
    }

    fn read_line(&mut self) -> McpResult<String> {
        let mut buf = String::new();
        let n = self.stdout.read_line(&mut buf).map_err(|e| McpError::Io(e.to_string()))?;
        if n == 0 {
            return Err(McpError::Io("server closed the pipe".into()));
        }
        Ok(buf.trim_end_matches(['\n', '\r']).to_string())
    }
}

/// The MCP client: owns the transport, tracks the next request id.
pub struct McpClient<T: Transport> {
    t: T,
    next_id: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub input_schema: Value,
}

impl<T: Transport> McpClient<T> {
    pub fn new(t: T) -> Self {
        Self { t, next_id: 0 }
    }

    fn request(&mut self, method: &str, params: Value) -> McpResult<Value> {
        self.next_id += 1;
        let id = self.next_id;
        let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.t.send_line(&req.to_string())?;
        // read responses (and ignore notifications) until our id answers
        for _ in 0..32 {
            let line = self.t.read_line()?;
            let v: Value = serde_json::from_str(&line)
                .map_err(|e| McpError::Protocol(format!("bad json from server: {e}")))?;
            if v.get("id").and_then(Value::as_u64) == Some(id) {
                if let Some(err) = v.get("error") {
                    return Err(McpError::Server {
                        code: err.get("code").and_then(Value::as_i64).unwrap_or(-1),
                        message: err.get("message").and_then(Value::as_str).unwrap_or("unknown").into(),
                    });
                }
                return Ok(v.get("result").cloned().unwrap_or(Value::Null));
            }
            // notification (no id) → skip
        }
        Err(McpError::Protocol("no response for request".into()))
    }

    /// MCP handshake. Returns server info (name/version).
    pub fn initialize(&mut self) -> McpResult<Value> {
        let info = self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "blink", "version": env!("CARGO_PKG_VERSION")}
            }),
        )?;
        // notifications/initialized (no id, no response expected)
        let note = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
        self.t.send_line(&note.to_string())?;
        Ok(info)
    }

    pub fn list_tools(&mut self) -> McpResult<Vec<McpTool>> {
        let res = self.request("tools/list", json!({}))?;
        let tools = res.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
        Ok(tools.into_iter().filter_map(|t| serde_json::from_value(t).ok()).collect())
    }

    pub fn call_tool(&mut self, name: &str, arguments: Value) -> McpResult<Value> {
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
    }

    /// Convenience: first text content of a tool result.
    pub fn call_tool_text(&mut self, name: &str, arguments: Value) -> McpResult<String> {
        let res = self.call_tool(name, arguments)?;
        Ok(res
            .pointer("/content/0/text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc as std_mpsc;
    use std::sync::{Arc, Mutex};

    /// In-memory duplex transport + a fake MCP server thread.
    struct Duplex {
        to_server_tx: std_mpsc::Sender<String>,
        from_server_rx: Mutex<std_mpsc::Receiver<String>>,
    }

    impl Transport for Duplex {
        fn send_line(&mut self, line: &str) -> McpResult<()> {
            self.to_server_tx.send(line.to_string()).map_err(|e| McpError::Io(e.to_string()))
        }
        fn read_line(&mut self) -> McpResult<String> {
            self.from_server_rx.lock().unwrap().recv().map_err(|e| McpError::Io(e.to_string()))
        }
    }

    fn fake_server(rx: std_mpsc::Receiver<String>, tx: std_mpsc::Sender<String>) {
        while let Ok(line) = rx.recv() {
            let v: Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let id = v.get("id").cloned().unwrap_or(Value::Null);
            let method = v.get("method").and_then(Value::as_str).unwrap_or("");
            let resp = match method {
                "initialize" => json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":"2024-11-05","serverInfo":{"name":"fake-excalidraw","version":"1.0"}}}),
                "tools/list" => json!({"jsonrpc":"2.0","id":id,"result":{"tools":[
                    {"name":"draw_shape","description":"Draw a shape on the canvas","input_schema":{"type":"object"}},
                    {"name":"clear_canvas","description":"Clear the canvas","input_schema":{"type":"object"}}
                ]}}),
                "tools/call" => {
                    let name = v.pointer("/params/name").and_then(Value::as_str).unwrap_or("");
                    if name == "boom" {
                        json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":"boom called"}})
                    } else {
                        json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":format!("drew {name}")}]}})
                    }
                }
                _ => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"method not found"}}),
            };
            let _ = tx.send(resp.to_string());
        }
    }

    fn client_with_server() -> McpClient<Duplex> {
        let (to_server_tx, server_rx) = std_mpsc::channel();
        let (to_client_tx, from_server_rx) = std_mpsc::channel();
        std::thread::spawn(move || fake_server(server_rx, to_client_tx));
        McpClient::new(Duplex { to_server_tx, from_server_rx: Mutex::new(from_server_rx) })
    }

    #[test]
    fn full_mcp_flow_initialize_list_call() {
        let mut c = client_with_server();
        let info = c.initialize().unwrap();
        assert_eq!(info.pointer("/serverInfo/name").and_then(Value::as_str), Some("fake-excalidraw"));

        let tools = c.list_tools().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "draw_shape");
        assert!(tools[1].description.contains("Clear"));

        let text = c.call_tool_text("draw_shape", json!({"kind":"smile"})).unwrap();
        assert_eq!(text, "drew draw_shape");
    }

    #[test]
    fn server_errors_surface() {
        let mut c = client_with_server();
        let _ = c.initialize().unwrap();
        let err = c.call_tool("boom", json!({})).unwrap_err();
        assert!(matches!(err, McpError::Server { code: -32000, .. }));
    }

    #[test]
    fn unknown_method_is_protocol_error_from_server() {
        let mut c = client_with_server();
        let _ = c.initialize().unwrap();
        let r = c.request("no/such", json!({}));
        assert!(matches!(r, Err(McpError::Server { code: -32601, .. })));
    }
}
