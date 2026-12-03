//! HTTP server、熱重載與優雅關閉（SPEC §3、§7）。

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::Router;
use axum::body::{Body, Bytes, HttpBody};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tokio::net::{TcpListener, TcpSocket};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::{Mutex, watch};

use crate::backend::{BackendState, Pool, ServicePool};
use crate::config::{self, ServerConfig, ServiceKind};
use crate::probe::{LoadReport, build_pool};
use crate::upstream::{CallLog, REQUEST_ID};
use crate::{admin, api, control};

pub struct App {
    pub pool: ArcSwap<Pool>,
    pub draining: AtomicBool,
    pub config_path: PathBuf,
    /// 啟動時的 server 設定；監聽位址等無法熱重載。
    pub boot_server: ServerConfig,
    reload_lock: Mutex<()>,
    shutdown: watch::Sender<bool>,
}

impl App {
    pub fn new(pool: Pool, config_path: PathBuf) -> Self {
        let boot_server = pool.config.server.clone();
        App {
            pool: ArcSwap::from_pointee(pool),
            draining: AtomicBool::new(false),
            config_path,
            boot_server,
            reload_lock: Mutex::new(()),
            shutdown: watch::channel(false).0,
        }
    }

    /// 進入 draining 並通知所有 listener 優雅關閉（SIGTERM / SIGINT 與 `ai-gateway shutdown` 共用）。
    pub fn begin_shutdown(&self) {
        self.draining.store(true, Ordering::Relaxed);
        self.shutdown.send_replace(true);
    }

    /// 重新載入設定並原子替換後端池。進行中的 request 持有舊池的 `Arc`，會用舊池完成。
    /// 設定檔有錯時保留舊設定。
    pub async fn reload(&self) -> Result<LoadReport, String> {
        let _serialized = self.reload_lock.lock().await;
        let config = config::load(&self.config_path).map_err(|e| format!("{e:#}"))?;
        let prev = self.pool.load_full();
        let mut warnings = Vec::new();
        let (a, b) = (&self.boot_server, &config.server);
        if a.listen != b.listen || a.admin_listen != b.admin_listen || a.control_socket != b.control_socket {
            warnings.push("server.listen / admin_listen / control_socket changes need a restart to take effect".to_string());
        }
        if a.max_body_bytes != b.max_body_bytes || a.shutdown_timeout_secs != b.shutdown_timeout_secs {
            warnings.push("server.max_body_bytes / shutdown_timeout_secs changes need a restart to take effect".to_string());
        }
        let (pool, mut report) = build_pool(config, prev.version + 1, Some(&prev)).await;
        report.warnings = warnings;
        self.pool.store(Arc::new(pool));
        let changes = serde_json::to_string(&report.changes).unwrap_or_default();
        tracing::info!(version = report.version, changes, disabled = report.disabled.len(), "config reloaded");
        Ok(report)
    }
}

/// `ai-gateway disable` / `enable` 的結果。
#[derive(Debug, Default)]
pub struct DisableOutcome {
    /// 每個符合的後端一行，例如 `embedding  gpu-1 (http://…)  disabled`。
    pub messages: Vec<String>,
    pub warnings: Vec<String>,
}

impl App {
    /// 手動停用後端，直到下次 reload 重新探測。`target` 為 `status` 顯示的編號，或比對後端的 `name` / url；
    /// 以 name / url 指定且未給 `service` 時套用到所有符合的 service。
    /// 與 reload 互斥：停用的是目前生效的池，不會在 reload 探測期間被新池蓋掉而沒有效果。
    pub async fn disable_backend(&self, target: &str, service: Option<&str>) -> Result<DisableOutcome, String> {
        self.set_backend_enabled(target, service, false).await
    }

    /// 強制啟用後端（解除手動停用、忽略探測失敗、清除 unhealthy），直到下次 reload 重新探測。
    /// 用於 reload 探測時後端只是排隊過久沒回應而被誤判失效的情況。指定方式同 `disable_backend`。
    pub async fn enable_backend(&self, target: &str, service: Option<&str>) -> Result<DisableOutcome, String> {
        self.set_backend_enabled(target, service, true).await
    }

    async fn set_backend_enabled(&self, target: &str, service: Option<&str>, enable: bool) -> Result<DisableOutcome, String> {
        let _serialized = self.reload_lock.lock().await;
        let pool = self.pool.load_full();
        let by_id = target.parse::<u32>().ok();
        let matches: Vec<_> = pool
            .numbered()
            .into_iter()
            .filter(|(id, svc, b)| {
                service.is_none_or(|s| service_matches(&svc.name, s))
                    && if let Some(n) = by_id { *id == n } else { b.name == target || b.url == target }
            })
            .collect();
        if matches.is_empty() {
            let scope = service.map(|k| format!(" in {k}")).unwrap_or_default();
            return Err(match by_id {
                Some(n) => format!("no backend #{n}{scope}; see `ai-gateway status`"),
                None => format!("no backend named or with url {target:?}{scope}"),
            });
        }
        let (done, already) = if enable { ("enabled", "already enabled") } else { ("disabled", "already disabled") };
        let mut out = DisableOutcome::default();
        for svc in pool.services() {
            let kind = &svc.name;
            let mut matched = false;
            for (id, _, b) in matches.iter().filter(|(_, s, _)| s.name == svc.name) {
                matched = true;
                let label = if b.name == b.url { b.url.clone() } else { format!("{} ({})", b.name, b.url) };
                let changed = if enable { b.enable_manually() } else { b.disable_manually() };
                out.messages.push(format!("#{id:<3} {kind:<10} {label}  {}", if changed { done } else { already }));
                if changed && enable {
                    tracing::warn!(service = %kind, backend = %b.url, "backend enabled manually");
                } else if changed {
                    tracing::warn!(service = %kind, backend = %b.url, "backend disabled manually");
                }
            }
            if matched && !enable && !svc.has_usable() {
                out.warnings.push(format!("all {kind} backends are now disabled; requests will get 503"));
            }
        }
        Ok(out)
    }
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/embeddings", post(api::embeddings::handle))
        .route("/v2/rerank", post(api::rerank::handle))
        .route("/v1/systemone", post(api::decision))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/decision/v2/rerank", post(api::decision_rerank::handle))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/healthcheck/{*service}", get(healthcheck))
        .layer(middleware::from_fn(access))
        .layer(DefaultBodyLimit::max(app.boot_server.max_body_bytes))
        .with_state(app)
}

/// 沿用 client 的 `x-request-id`，沒有則產生；轉送給後端並回在回應上。
/// 每個 request（健康檢查除外）寫一行 access log（target `access`），含呼叫過的後端與結果。
async fn access(mut req: Request, next: Next) -> Response {
    let started = Instant::now();
    let id = match req.headers().get(REQUEST_ID) {
        Some(v) => v.clone(),
        None => {
            let v = HeaderValue::from_str(&uuid::Uuid::new_v4().to_string()).expect("uuid is a valid header");
            req.headers_mut().insert(REQUEST_ID, v.clone());
            v
        }
    };
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let client = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip().to_string());
    let log = CallLog::default();
    req.extensions_mut().insert(log.clone());

    let resp = next.run(req).await;
    let header_ms = started.elapsed().as_secs_f64() * 1000.0;

    let (mut parts, body) = resp.into_parts();
    parts.headers.insert(REQUEST_ID, id.clone());
    if path == "/healthz" || path == "/readyz" || path.starts_with("/healthcheck/") {
        return Response::from_parts(parts, body);
    }
    let entry = AccessEntry {
        request_id: id.to_str().unwrap_or("").to_string(),
        client: client.unwrap_or_default(),
        method: method.to_string(),
        path,
        status: parts.status.as_u16(),
        duration_ms: header_ms,
        started,
        log,
    };
    Response::from_parts(parts, Body::new(LoggedBody { inner: body, entry: Some(entry) }))
}

/// access log 一行的內容；在回應 body 傳完（或 client 中斷）時寫出，串流回應的 `usage` 才拿得到。
struct AccessEntry {
    request_id: String,
    client: String,
    method: String,
    path: String,
    status: u16,
    duration_ms: f64,
    started: Instant,
    log: CallLog,
}

impl AccessEntry {
    fn emit(self) {
        let s = self.log.summary();
        let usage = s.usage.map(|u| u.to_string());
        let total_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        // event name 帶 service，供日誌檔依 service 分檔（layer filter 只看得到 metadata，看不到欄位值）
        macro_rules! access {
            ($name:literal, $service:expr) => {
                tracing::info!(
                    name: $name,
                    target: "access",
                    request_id = self.request_id,
                    client = self.client,
                    method = self.method,
                    path = self.path,
                    service = $service,
                    group = s.group.as_deref(),
                    status = self.status,
                    duration_ms = self.duration_ms,
                    total_ms,
                    items = s.items,
                    chunks = s.chunks,
                    backends = s.backends,
                    fallback = s.fallback,
                    usage,
                    "request"
                )
            };
        }
        match service_of(&self.path) {
            Some(ServiceKind::Embedding) => access!("access_embedding", "embedding"),
            Some(ServiceKind::Reranker) => access!("access_reranker", "reranker"),
            Some(ServiceKind::Decision) => access!("access_decision", "decision"),
            // 依 group 欄位分檔（見 logging::ChatLogs）；model 找不到群組（400 / 404）時沒有 group，寫到主檔
            Some(ServiceKind::Chat) if s.group.is_some() => access!("access_chat", "chat"),
            Some(ServiceKind::Chat) => access!("access", "chat"),
            None => access!("access", None::<&str>),
        }
    }
}

/// 端點對應的 service（依實際使用的後端）；`/decision/v2/rerank` 由 decision 後端處理，歸 decision。
/// chat 的群組由 handler 依 `model` 記到 `CallLog`（找不到群組時不記）。
pub fn service_of(path: &str) -> Option<ServiceKind> {
    match path {
        "/v1/embeddings" => Some(ServiceKind::Embedding),
        "/v2/rerank" => Some(ServiceKind::Reranker),
        "/v1/systemone" | "/decision/v2/rerank" => Some(ServiceKind::Decision),
        "/v1/chat/completions" => Some(ServiceKind::Chat),
        _ => None,
    }
}

/// 包住回應 body，被丟棄時寫 access log。
struct LoggedBody {
    inner: Body,
    entry: Option<AccessEntry>,
}

impl HttpBody for LoggedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for LoggedBody {
    fn drop(&mut self) {
        // 先丟棄內層 body，讓串流裡的 usage 掃描先記到 CallLog
        drop(std::mem::replace(&mut self.inner, Body::empty()));
        if let Some(entry) = self.entry.take() {
            entry.emit();
        }
    }
}

async fn healthz(State(app): State<Arc<App>>) -> Response {
    if app.draining.load(Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"status": "draining"}))).into_response();
    }
    axum::Json(json!({"status": "ok"})).into_response()
}

async fn readyz(State(app): State<Arc<App>>) -> Response {
    if app.draining.load(Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"status": "draining"}))).into_response();
    }
    let pool = app.pool.load();
    let unavailable: Vec<&str> = pool.services().filter(|s| !s.has_usable()).map(|s| s.name.as_str()).collect();
    if unavailable.is_empty() {
        axum::Json(json!({"status": "ready"})).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"status": "not_ready", "unavailable": unavailable}))).into_response()
    }
}

/// 單一 service 的健康檢查：至少一個一般後端（不含 fallback）為 `enabled` 才回 `200`。
/// `service` 為後端池名稱（`embedding`、`chat/ocr` 等）；`chat` 檢查所有群組，每一組都正常才回 `200`。
/// 未知或未設定的 service 回 `404`；draining 時回 `503`。
async fn healthcheck(State(app): State<Arc<App>>, Path(service): Path<String>) -> Response {
    let pool = app.pool.load();
    let pools: Vec<&ServicePool> = if service == "chat" { pool.chat.values().collect() } else { pool.service(&service).into_iter().collect() };
    if pools.is_empty() {
        return (StatusCode::NOT_FOUND, axum::Json(json!({"status": "unknown_service", "service": service}))).into_response();
    }
    if app.draining.load(Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"status": "draining", "service": service}))).into_response();
    }
    let counts = |svc: &ServicePool| {
        let regular: Vec<_> = svc.backends.iter().filter(|b| !b.fallback).collect();
        (regular.iter().filter(|b| b.state() == BackendState::Enabled).count(), regular.len())
    };
    let ok = pools.iter().all(|s| counts(s).0 > 0);
    let (healthy, total) = pools.iter().map(|s| counts(s)).fold((0, 0), |a, c| (a.0 + c.0, a.1 + c.1));
    let mut body = json!({"status": if ok { "ok" } else { "unavailable" }, "service": service, "healthy": healthy, "total": total});
    if service == "chat" {
        let groups: serde_json::Map<String, serde_json::Value> = pool
            .chat
            .iter()
            .map(|(g, s)| {
                let (healthy, total) = counts(s);
                (g.clone(), json!({"healthy": healthy, "total": total}))
            })
            .collect();
        body["groups"] = groups.into();
    }
    let status = if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (status, axum::Json(body)).into_response()
}

/// `--service` 篩選：完全相同，或以 `chat` 指定所有 chat 群組。
fn service_matches(name: &str, filter: &str) -> bool {
    name == filter || name.strip_prefix(filter).is_some_and(|rest| rest.starts_with('/'))
}

/// 設定 `SO_REUSEPORT`，升級 binary 時新舊 process 可同時監聽同一個埠。
fn bind_reuseport(addr: SocketAddr) -> std::io::Result<TcpListener> {
    let socket = if addr.is_ipv4() { TcpSocket::new_v4()? } else { TcpSocket::new_v6()? };
    socket.set_reuseaddr(true)?;
    socket.set_reuseport(true)?;
    socket.set_nodelay(true)?;
    socket.bind(addr)?;
    socket.listen(1024)
}

pub async fn serve(config_path: PathBuf) -> anyhow::Result<()> {
    let config = config::load(&config_path)?;
    tracing::info!(config = %config.path.display(), "probing backends");
    let (pool, report) = build_pool(config, 1, None).await;
    tracing::info!(version = report.version, disabled = report.disabled.len(), "config loaded");
    let app = Arc::new(App::new(pool, config_path));
    let server = app.boot_server.clone();

    let control = control::bind(&server.control_socket)?;
    let listener = bind_reuseport(server.listen).map_err(|e| anyhow::anyhow!("cannot listen on {}: {e}", server.listen))?;
    let admin_listener = match server.admin_listen {
        Some(addr) => Some(TcpListener::bind(addr).await.map_err(|e| anyhow::anyhow!("cannot listen on {addr}: {e}"))?),
        None => None,
    };
    tracing::info!(listen = %server.listen, admin = ?server.admin_listen, control = %server.control_socket.display(), "ai-gateway started");

    let shutdown_rx = app.shutdown.subscribe();
    let wait_shutdown = |mut rx: watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|v| *v).await;
    };

    tokio::spawn(control::serve(control, app.clone()));
    tokio::spawn(handle_signals(app.clone()));
    if let Some(l) = admin_listener {
        let admin = axum::serve(l, admin::router(app.clone())).with_graceful_shutdown(wait_shutdown(shutdown_rx.clone()));
        tokio::spawn(async move { admin.await });
    }
    let main = tokio::spawn(
        axum::serve(listener, router(app.clone()).into_make_service_with_connect_info::<SocketAddr>())
            .with_graceful_shutdown(wait_shutdown(shutdown_rx.clone()))
            .into_future(),
    );

    wait_shutdown(shutdown_rx).await;
    tracing::info!(timeout_secs = server.shutdown_timeout_secs, "draining in-flight requests");
    match tokio::time::timeout(Duration::from_secs(server.shutdown_timeout_secs), main).await {
        Ok(_) => tracing::info!("all in-flight requests finished"),
        Err(_) => {
            let pool = app.pool.load();
            let inflight: i64 = pool
                .services()
                .flat_map(|s| s.backends.iter())
                .map(|b| b.stats.inflight.load(Ordering::Relaxed))
                .sum();
            tracing::warn!(inflight, "shutdown timeout reached; exiting with unfinished requests");
        }
    }
    let _ = std::fs::remove_file(&server.control_socket);
    Ok(())
}

/// SIGHUP：熱重載；SIGTERM / SIGINT：進入 draining 並優雅關閉。
async fn handle_signals(app: Arc<App>) {
    let mut hup = signal(SignalKind::hangup()).expect("install SIGHUP handler");
    let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    let mut int = signal(SignalKind::interrupt()).expect("install SIGINT handler");
    loop {
        tokio::select! {
            _ = hup.recv() => {
                let app = app.clone();
                tokio::spawn(async move {
                    if let Err(e) = app.reload().await {
                        tracing::error!(error = %e, "reload failed; keeping current config");
                    }
                });
            }
            _ = term.recv() => break,
            _ = int.recv() => break,
        }
    }
    app.begin_shutdown();
}
