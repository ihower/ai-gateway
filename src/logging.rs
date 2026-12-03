//! 日誌輸出：stdout 與依 service 分開的日誌檔（SPEC §9.1）。

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tracing_appender::non_blocking::{NonBlocking, NonBlockingBuilder, WorkerGuard};
use tracing_appender::rolling::{Builder, Rotation};
use tracing_subscriber::Layer;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;

/// 依 service 分檔的 access log：(event name, service)。event name 由 `server` 的 access log 設定，
/// 因為 layer filter 只看得到 metadata，看不到欄位值。
pub const ACCESS_EVENT_NAMES: [(&str, &str); 3] =
    [("access_embedding", "embedding"), ("access_reranker", "reranker"), ("access_decision", "decision")];

/// chat 的 access log event name；依 `group` 欄位再分檔（見 `ChatLogs`）。
pub const CHAT_ACCESS_EVENT: &str = "access_chat";

/// 寫檔用的 guard：要活到 process 結束，drop 時才會把緩衝中的日誌寫完（含執行中才開的 chat 群組檔）。
#[derive(Default)]
pub struct LogGuards {
    guards: Vec<WorkerGuard>,
    chat: Option<ChatLogs>,
}

impl Drop for LogGuards {
    fn drop(&mut self) {
        if let Some(chat) = &self.chat {
            let mut inner = chat.0.lock().unwrap();
            inner.writers.clear();
            inner.guards.clear();
        }
    }
}

/// stdout 輸出全部 JSON 日誌（`RUST_LOG` 過濾，預設 `info`）。有 `log_dir` 時另寫檔（UTC 每日切檔、保留 `keep` 個）：
/// 各 service 的 access log 寫到 `ai-gateway-<service>.log.YYYY-MM-DD`，chat 每個群組寫到 `ai-gateway-chat-<group>.log.YYYY-MM-DD`，
/// 其餘寫到 `ai-gateway.log.YYYY-MM-DD`。
pub fn subscriber(log_dir: Option<&Path>, keep: usize) -> anyhow::Result<(impl tracing::Subscriber + Send + Sync, LogGuards)> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    let stdout = tracing_subscriber::fmt::layer().json();
    let mut guards = LogGuards::default();
    let mut files = Vec::new();
    if let Some(dir) = log_dir {
        let mut open = |prefix: &str| -> anyhow::Result<_> {
            let (writer, guard) = open_appender(dir, prefix, keep)?;
            guards.guards.push(guard);
            Ok(tracing_subscriber::fmt::layer().json().with_ansi(false).with_writer(writer))
        };
        let is_service_access =
            |m: &tracing::Metadata<'_>| m.name() == CHAT_ACCESS_EVENT || ACCESS_EVENT_NAMES.iter().any(|(name, _)| m.name() == *name);
        files.push(open("ai-gateway.log")?.with_filter(filter_fn(move |m| !is_service_access(m))).boxed());
        for (name, service) in ACCESS_EVENT_NAMES {
            files.push(open(&format!("ai-gateway-{service}.log"))?.with_filter(filter_fn(move |m| m.name() == name)).boxed());
        }
        // chat 群組由設定檔決定、reload 可新增，所以在寫入時才依 group 開檔
        let chat = ChatLogs::new(dir, keep);
        guards.chat = Some(chat.clone());
        let layer = tracing_subscriber::fmt::layer().json().with_ansi(false).with_writer(chat);
        files.push(layer.with_filter(filter_fn(|m| m.name() == CHAT_ACCESS_EVENT)).boxed());
    }
    Ok((tracing_subscriber::registry().with(filter).with(stdout).with(files), guards))
}

fn open_appender(dir: &Path, prefix: &str, keep: usize) -> anyhow::Result<(NonBlocking, WorkerGuard)> {
    let appender = Builder::new().rotation(Rotation::DAILY).filename_prefix(prefix).max_log_files(keep.max(1)).build(dir)?;
    // lossy(false)：緩衝滿時等待寫入，而不是丟掉 access log
    Ok(NonBlockingBuilder::default().lossy(false).finish(appender))
}

/// chat access log 的 writer：每行（一個 event）讀出 `fields.group`，寫到 `ai-gateway-chat-<group>.log`，第一次寫入時才開檔。
#[derive(Clone)]
struct ChatLogs(Arc<Mutex<ChatLogsInner>>);

struct ChatLogsInner {
    dir: PathBuf,
    keep: usize,
    writers: HashMap<String, NonBlocking>,
    guards: Vec<WorkerGuard>,
}

impl ChatLogs {
    fn new(dir: &Path, keep: usize) -> Self {
        ChatLogs(Arc::new(Mutex::new(ChatLogsInner { dir: dir.to_path_buf(), keep, writers: HashMap::new(), guards: Vec::new() })))
    }

    fn write_line(&self, line: &[u8]) {
        let group = serde_json::from_slice::<serde_json::Value>(line)
            .ok()
            .and_then(|v| v["fields"]["group"].as_str().map(String::from))
            // 群組名稱已在設定檔驗證過；這裡再檢查一次，避免組出奇怪的檔名
            .filter(|g| !g.is_empty() && g.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
        let prefix = match &group {
            Some(g) => format!("ai-gateway-chat-{g}.log"),
            None => "ai-gateway-chat.log".to_string(),
        };
        let mut inner = self.0.lock().unwrap();
        if !inner.writers.contains_key(&prefix) {
            match open_appender(&inner.dir, &prefix, inner.keep) {
                Ok((writer, guard)) => {
                    inner.guards.push(guard);
                    inner.writers.insert(prefix.clone(), writer);
                }
                Err(e) => {
                    eprintln!("ai-gateway: cannot open log file {prefix}: {e:#}");
                    return;
                }
            }
        }
        let _ = inner.writers.get_mut(&prefix).expect("just inserted").write_all(line);
    }
}

/// 收集一個 event 格式化後的內容，drop 時整行交給 `ChatLogs`。
struct ChatLine {
    logs: ChatLogs,
    buf: Vec<u8>,
}

impl Write for ChatLine {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for ChatLine {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            self.logs.write_line(&self.buf);
        }
    }
}

impl<'a> MakeWriter<'a> for ChatLogs {
    type Writer = ChatLine;

    fn make_writer(&'a self) -> ChatLine {
        ChatLine { logs: self.clone(), buf: Vec::new() }
    }
}
