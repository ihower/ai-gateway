//! 日誌輸出：stdout 與依 service 分開的日誌檔（SPEC §9.1）。

use std::path::Path;

use tracing_appender::non_blocking::{NonBlockingBuilder, WorkerGuard};
use tracing_appender::rolling::{Builder, Rotation};
use tracing_subscriber::Layer;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;

/// 依 service 分檔的 access log：(event name, service)。event name 由 `server` 的 access log 設定，
/// 因為 layer filter 只看得到 metadata，看不到欄位值。
pub const ACCESS_EVENT_NAMES: [(&str, &str); 4] = [
    ("access_embedding", "embedding"),
    ("access_reranker", "reranker"),
    ("access_decision", "decision"),
    ("access_chat", "chat"),
];

/// stdout 輸出全部 JSON 日誌（`RUST_LOG` 過濾，預設 `info`）。有 `log_dir` 時另寫檔（UTC 每日切檔、保留 `keep` 個）：
/// 各 service 的 access log 寫到 `ai-gateway-<service>.log.YYYY-MM-DD`，其餘寫到 `ai-gateway.log.YYYY-MM-DD`。
/// 回傳的 guard 要活到 process 結束，drop 時才會把緩衝中的日誌寫完。
pub fn subscriber(
    log_dir: Option<&Path>,
    keep: usize,
) -> anyhow::Result<(impl tracing::Subscriber + Send + Sync, Vec<WorkerGuard>)> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    let stdout = tracing_subscriber::fmt::layer().json();
    let mut guards = Vec::new();
    let mut files = Vec::new();
    if let Some(dir) = log_dir {
        let mut open = |prefix: &str| -> anyhow::Result<_> {
            let appender = Builder::new().rotation(Rotation::DAILY).filename_prefix(prefix).max_log_files(keep.max(1)).build(dir)?;
            // lossy(false)：緩衝滿時等待寫入，而不是丟掉 access log
            let (writer, guard) = NonBlockingBuilder::default().lossy(false).finish(appender);
            guards.push(guard);
            Ok(tracing_subscriber::fmt::layer().json().with_ansi(false).with_writer(writer))
        };
        let is_service_access = |m: &tracing::Metadata<'_>| ACCESS_EVENT_NAMES.iter().any(|(name, _)| m.name() == *name);
        files.push(open("ai-gateway.log")?.with_filter(filter_fn(move |m| !is_service_access(m))).boxed());
        for (name, service) in ACCESS_EVENT_NAMES {
            files.push(open(&format!("ai-gateway-{service}.log"))?.with_filter(filter_fn(move |m| m.name() == name)).boxed());
        }
    }
    Ok((tracing_subscriber::registry().with(filter).with(stdout).with(files), guards))
}
