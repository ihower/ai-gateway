//! 以假後端驗證拆分合併、探測停用、重試與熱重載。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use ai_gateway::config;
use ai_gateway::probe::build_pool;
use ai_gateway::server::{App, router};
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde_json::{Value, json};

const OK: u64 = 0;
const FAIL: u64 = 1;
const BAD_REQUEST: u64 = 2;

/// 假後端：embedding 向量為 `[字串長度, 後端 id]`；rerank 分數為文件長度；decision 回傳後端 id，
/// 若是相關度題目（`relevant`）則以 state 中 document 的長度為機率。
struct Mock {
    id: u64,
    hits: AtomicUsize,
    mode: AtomicU64,
    delay_ms: AtomicU64,
    /// 同時處理中的 decision request 數與其峰值。
    active: AtomicUsize,
    peak: AtomicUsize,
}

impl Mock {
    async fn pause(&self) {
        let ms = self.delay_ms.load(Ordering::Relaxed);
        if ms > 0 {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        }
    }

    fn failure(&self, probe: bool) -> Option<Response> {
        if probe {
            return None;
        }
        self.hits.fetch_add(1, Ordering::Relaxed);
        match self.mode.load(Ordering::Relaxed) {
            FAIL => Some((StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response()),
            BAD_REQUEST => Some((StatusCode::BAD_REQUEST, axum::Json(json!({"error": "too long"}))).into_response()),
            _ => None,
        }
    }
}

async fn mock_embeddings(State(m): State<Arc<Mock>>, axum::Json(req): axum::Json<Value>) -> Response {
    let inputs: Vec<String> = match &req["input"] {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
        _ => vec![],
    };
    if let Some(r) = m.failure(inputs == ["ping"]) {
        return r;
    }
    m.pause().await;
    // 刻意倒序回傳，驗證 gateway 依 index 排序
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .rev()
        .map(|(i, s)| json!({"object": "embedding", "index": i, "embedding": [s.len() as f64, m.id as f64]}))
        .collect();
    let n = inputs.len();
    axum::Json(json!({"object": "list", "model": "mock", "data": data, "usage": {"prompt_tokens": n, "total_tokens": n}}))
        .into_response()
}

async fn mock_rerank(State(m): State<Arc<Mock>>, axum::Json(req): axum::Json<Value>) -> Response {
    let docs: Vec<String> = req["documents"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    if let Some(r) = m.failure(req["query"] == "ping") {
        return r;
    }
    m.pause().await;
    let with_docs = req["return_documents"] == true;
    let mut results: Vec<Value> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let mut r = json!({"index": i, "relevance_score": d.len() as f64 / 100.0});
            if with_docs {
                r["document"] = json!({"text": d});
            }
            r
        })
        .collect();
    results.sort_by(|a, b| b["relevance_score"].as_f64().partial_cmp(&a["relevance_score"].as_f64()).unwrap());
    if let Some(n) = req["top_n"].as_u64() {
        results.truncate(n as usize);
    }
    axum::Json(json!({"id": format!("mock-{}", m.id), "results": results, "meta": {"billed_units": {"search_units": 1}}}))
        .into_response()
}

async fn mock_decision(State(m): State<Arc<Mock>>, axum::Json(req): axum::Json<Value>) -> Response {
    if let Some(r) = m.failure(req["state"] == "ping") {
        return r;
    }
    let now = m.active.fetch_add(1, Ordering::SeqCst) + 1;
    m.peak.fetch_max(now, Ordering::SeqCst);
    m.pause().await;
    m.active.fetch_sub(1, Ordering::SeqCst);
    if req["questions"]["relevant"]["type"] == "noul" {
        let state = req["state"].as_str().unwrap();
        let doc = state.split_once("Document: ").map_or("", |(_, d)| d);
        return axum::Json(json!({"model": format!("mock-{}", m.id),
            "answers": {"relevant": {"type": "noul", "noul": doc.len() as f64 / 100.0}}, "usage": {"input_tokens": 10}}))
        .into_response();
    }
    axum::Json(json!({"model": "mock", "answers": {"backend": {"type": "choice", "choice": m.id.to_string()}}})).into_response()
}

/// OpenAI chat completions：回覆內容為後端 id；`stream: true` 時以 SSE 分兩個 chunk 回傳。
async fn mock_chat(State(m): State<Arc<Mock>>, axum::Json(req): axum::Json<Value>) -> Response {
    let probe = req["messages"][0]["content"] == "ping";
    if let Some(r) = m.failure(probe) {
        return r;
    }
    let usage = json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7});
    if req["stream"] == true {
        // OpenAI 格式：client 帶 stream_options.include_usage 才在最後多一個帶 usage 的 chunk
        let usage_chunk = if req["stream_options"]["include_usage"] == true {
            format!("data: {}\n\n", json!({"object": "chat.completion.chunk", "choices": [], "usage": usage}))
        } else {
            String::new()
        };
        let body = format!(
            "data: {}\n\ndata: {}\n\n{usage_chunk}data: [DONE]\n\n",
            json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "backend-"}}], "usage": null}),
            json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": m.id.to_string()}}], "usage": null}),
        );
        return ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], body).into_response();
    }
    axum::Json(json!({"object": "chat.completion", "model": "mock",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": m.id.to_string()}, "finish_reason": "stop"}],
        "usage": usage}))
    .into_response()
}

async fn spawn_mock(id: u64) -> (String, Arc<Mock>) {
    let mock = Arc::new(Mock {
        id,
        hits: AtomicUsize::new(0),
        mode: AtomicU64::new(OK),
        delay_ms: AtomicU64::new(0),
        active: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/v1/embeddings", post(mock_embeddings))
        .route("/v2/rerank", post(mock_rerank))
        .route("/v1/systemone", post(mock_decision))
        .route("/v1/chat/completions", post(mock_chat))
        .with_state(mock.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, mock)
}

/// 一個沒有人在聽的位址。
async fn dead_url() -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    drop(l);
    url
}

fn config_yaml(dir: &std::path::Path, emb: &[&str], rr: &[&str], dec: &[&str]) -> String {
    let list = |urls: &[&str]| urls.iter().map(|u| format!("\n      - url: \"{u}\"")).collect::<String>();
    format!(
        r#"
server:
  listen: "127.0.0.1:0"
  control_socket: "{sock}"
defaults:
  connect_timeout_ms: 300
  request_timeout_ms: 5000
probe:
  timeout_ms: 1000
services:
  embedding:
    backends:{e}
  reranker:
    backends:{r}
  decision:
    backends:{d}
"#,
        sock = dir.join("control.sock").display(),
        e = list(emb),
        r = list(rr),
        d = list(dec)
    )
}

struct Gateway {
    url: String,
    app: Arc<App>,
    config_path: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

async fn start_gateway(yaml: impl FnOnce(&std::path::Path) -> String) -> (Gateway, ai_gateway::probe::LoadReport) {
    logs();
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, yaml(dir.path())).unwrap();
    let cfg = config::load(&config_path).unwrap();
    let (pool, report) = build_pool(cfg, 1, None).await;
    let app = Arc::new(App::new(pool, config_path.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let r = router(app.clone());
    let r = r.into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move { axum::serve(listener, r).await.unwrap() });
    (Gateway { url, app, config_path, _dir: dir }, report)
}

/// 各後端成功處理的筆數（`BackendStats.items`），依設定順序，fallback 在最後。
fn items(gw: &Gateway, kind: config::ServiceKind) -> Vec<u64> {
    gw.app.pool.load().service(kind.as_str()).unwrap().backends.iter().map(|b| b.stats.items.load(Ordering::Relaxed)).collect()
}

async fn post_json(url: &str, body: Value) -> (StatusCode, Value) {
    let resp = reqwest::Client::new().post(url).json(&body).send().await.unwrap();
    let status = resp.status();
    (status, resp.json().await.unwrap_or(Value::Null))
}

#[tokio::test]
async fn embeddings_are_split_and_merged_in_order() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, report) = start_gateway(|d| config_yaml(d, &[&u1, &u2], &[&u1], &[&u1])).await;
    assert!(report.disabled.is_empty());

    let inputs = ["a", "bb", "ccc", "dddd", "eeeee"];
    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"model": "x", "input": inputs})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 5);
    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["index"], json!(i));
        assert_eq!(item["embedding"][0], json!((i + 1) as f64));
    }
    // 兩台各分到一段
    let backends: Vec<f64> = data.iter().map(|d| d["embedding"][1].as_f64().unwrap()).collect();
    assert!(backends.contains(&1.0) && backends.contains(&2.0));
    assert_eq!(body["usage"], json!({"prompt_tokens": 5, "total_tokens": 5}));
    assert_eq!(m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed), 2);
    // requests 各 +1，items 依拆分各記自己那一份
    let mut split = items(&gw, config::ServiceKind::Embedding);
    split.sort();
    assert_eq!(split, vec![2, 3]);

    // 單一字串：只打一台
    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "hello"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["data"][0]["embedding"][0], json!(5.0));
    assert_eq!(m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed), 3);
    assert_eq!(items(&gw, config::ServiceKind::Embedding).iter().sum::<u64>(), 6);
}

#[tokio::test]
async fn unreachable_backend_is_disabled_at_startup() {
    let (u1, m1) = spawn_mock(1).await;
    let dead = dead_url().await;
    let (gw, report) = start_gateway(|d| config_yaml(d, &[&u1, &dead], &[&u1], &[&u1])).await;
    assert_eq!(report.disabled.len(), 1);
    assert_eq!(report.disabled[0].url, dead);

    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": ["a", "b", "c"]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(m1.hits.load(Ordering::Relaxed), 1, "all inputs go to the only enabled backend");
    let errors = gw.app.pool.load().embedding.backends[1].stats.errors.load(Ordering::Relaxed);
    assert_eq!(errors, 0, "disabled backend is never called");
}

#[tokio::test]
async fn all_disabled_returns_503() {
    let (u1, _m1) = spawn_mock(1).await;
    let dead = dead_url().await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&dead])).await;
    let (status, _) = post_json(&format!("{}/v1/systemone", gw.url), json!({"state": "x", "questions": {}})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let resp = reqwest::get(format!("{}/readyz", gw.url)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn rerank_merges_by_score_with_top_n() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1, &u2], &[&u1])).await;
    let docs = ["aaa", "a", "aaaaa", "aa", "aaaa"];
    let (status, body) =
        post_json(&format!("{}/v2/rerank", gw.url), json!({"query": "q", "documents": docs, "top_n": 3})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let idx: Vec<u64> = body["results"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
    assert_eq!(idx, vec![2, 4, 0]);
    assert_eq!(body["meta"]["billed_units"]["search_units"], json!(2));
    assert!(!body["id"].as_str().unwrap().starts_with("mock-"));
    assert_eq!(m1.hits.load(Ordering::Relaxed), 1);
    assert_eq!(m2.hits.load(Ordering::Relaxed), 1);
    let mut split = items(&gw, config::ServiceKind::Reranker);
    split.sort();
    assert_eq!(split, vec![2, 3]);
}

#[tokio::test]
async fn decision_round_robins_whole_request() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&u1, &u2])).await;
    let mut seen = Vec::new();
    for _ in 0..4 {
        let resp = reqwest::Client::new()
            .post(format!("{}/v1/systemone", gw.url))
            .header("x-request-id", "abc")
            .json(&json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.headers()["x-request-id"], "abc");
        let body: Value = resp.json().await.unwrap();
        seen.push(body["answers"]["backend"]["choice"].as_str().unwrap().to_string());
    }
    assert_eq!(seen, vec!["1", "2", "1", "2"]);
    assert_eq!(m1.hits.load(Ordering::Relaxed), 2);
    assert_eq!(m2.hits.load(Ordering::Relaxed), 2);
}

/// 在設定檔末尾（`services` 底下）加上 chat 區塊：一個群組 `main`，接受 model `m`。
fn with_chat(yaml: String, urls: &[&str]) -> String {
    with_chat_groups(yaml, &[("main", &["m"], urls)])
}

/// 同 `with_chat`，可設定多個群組：(群組名稱, models, 後端 URL)。
fn with_chat_groups(yaml: String, groups: &[(&str, &[&str], &[&str])]) -> String {
    let mut out = format!("{yaml}  chat:\n    groups:\n");
    for (name, models, urls) in groups {
        let models = models.iter().map(|m| format!("\"{m}\"")).collect::<Vec<_>>().join(", ");
        let list = urls.iter().map(|u| format!("\n          - url: \"{u}\"")).collect::<String>();
        out.push_str(&format!("      {name}:\n        models: [{models}]\n        backends:{list}\n"));
    }
    out
}

#[tokio::test]
async fn chat_round_robins_and_streams() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, report) = start_gateway(|d| with_chat(config_yaml(d, &[&u1], &[&u1], &[&u1]), &[&u1, &u2])).await;
    assert!(report.disabled.is_empty());
    assert!(report.changes.contains_key("chat/main"));
    let url = format!("{}/v1/chat/completions", gw.url);
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let mut seen = Vec::new();
    for _ in 0..4 {
        let (status, out) = post_json(&url, body.clone()).await;
        assert_eq!(status, StatusCode::OK);
        seen.push(out["choices"][0]["message"]["content"].as_str().unwrap().to_string());
    }
    assert_eq!(seen, vec!["1", "2", "1", "2"]);
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (2, 2));

    // stream: true → SSE 原樣轉發
    let mut stream_body = body.clone();
    stream_body["stream"] = json!(true);
    let resp = reqwest::Client::new().post(&url).json(&stream_body).send().await.unwrap();
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    let text = resp.text().await.unwrap();
    assert!(text.contains("\"backend-\"") && text.ends_with("data: [DONE]\n\n"), "{text}");

    // 4xx 原樣回傳
    m1.mode.store(BAD_REQUEST, Ordering::Relaxed);
    m2.mode.store(BAD_REQUEST, Ordering::Relaxed);
    let (status, out) = post_json(&url, body).await;
    assert_eq!((status, out), (StatusCode::BAD_REQUEST, json!({"error": "too long"})));

    let st = gw.app.pool.load().status();
    assert_eq!(st.services["chat/main"].len(), 2);
}

#[tokio::test]
async fn chat_routes_by_model_to_groups() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (u3, m3) = spawn_mock(3).await;
    let (gw, report) = start_gateway(|d| {
        with_chat_groups(config_yaml(d, &[&u1], &[&u1], &[&u1]), &[("ocr", &["ocr-1", "ocr-alias"], &[&u1, &u2]), ("plamo", &["plamo"], &[&u3])])
    })
    .await;
    assert!(report.disabled.is_empty(), "{:?}", report.disabled);
    let base = (m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed), m3.hits.load(Ordering::Relaxed));
    let url = format!("{}/v1/chat/completions", gw.url);
    let ask = |model: Value| {
        let url = url.clone();
        async move { post_json(&url, json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})).await }
    };
    let mut seen = Vec::new();
    for model in ["ocr-1", "ocr-alias", "plamo", "plamo"] {
        let (status, out) = ask(json!(model)).await;
        assert_eq!(status, StatusCode::OK);
        seen.push(out["choices"][0]["message"]["content"].as_str().unwrap().to_string());
    }
    assert_eq!(seen, ["1", "2", "3", "3"]);
    let after = (m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed), m3.hits.load(Ordering::Relaxed));
    assert_eq!((after.0 - base.0, after.1 - base.1, after.2 - base.2), (1, 1, 2));

    let (status, out) = ask(json!("gpt-4")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(out["error"]["code"], "model_not_found");
    for model in [Value::Null, json!(""), json!(1)] {
        let (status, out) = ask(model.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{model}: {out}");
    }

    // 每組各自的後端池與健康檢查；chat 為所有群組
    let st = gw.app.pool.load().status();
    assert_eq!((st.services["chat/ocr"].len(), st.services["chat/plamo"].len()), (2, 1));
    let get = |s: &str| reqwest::get(format!("{}/healthcheck/{s}", gw.url));
    let body: Value = get("chat/ocr").await.unwrap().json().await.unwrap();
    assert_eq!(body, json!({"status": "ok", "service": "chat/ocr", "healthy": 2, "total": 2}));
    gw.app.disable_backend(&u3, Some("chat/plamo")).await.unwrap();
    let resp = get("chat").await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "one group down");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["groups"], json!({"ocr": {"healthy": 2, "total": 2}, "plamo": {"healthy": 0, "total": 1}}));
    assert_eq!(get("chat/nope").await.unwrap().status(), StatusCode::NOT_FOUND);

    // --service chat 套用到所有群組
    let out = gw.app.disable_backend(&u1, Some("chat")).await.unwrap();
    assert_eq!(out.messages.len(), 1, "{:?}", out.messages);
    assert_eq!(gw.app.pool.load().service("embedding").unwrap().backends[0].state(), ai_gateway::backend::BackendState::Enabled);
}

#[tokio::test]
async fn healthcheck_per_service_ignores_fallback() {
    let (u1, _m1) = spawn_mock(1).await;
    let (fb, _mf) = spawn_mock(9).await;
    let dead = dead_url().await;
    // embedding 只有 fallback 活著、reranker 正常、chat 未設定
    let (gw, _) = start_gateway(|d| with_fallback(config_yaml(d, &[&dead], &[&u1], &[&u1]), &fb)).await;
    let get = |s: &str| reqwest::get(format!("{}/healthcheck/{s}", gw.url));

    let resp = get("embedding").await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "fallback does not count");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body, json!({"status": "unavailable", "service": "embedding", "healthy": 0, "total": 1}));
    // 對照：/readyz 把 fallback 算成可用
    assert_eq!(reqwest::get(format!("{}/readyz", gw.url)).await.unwrap().status(), StatusCode::OK);

    let resp = get("reranker").await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body, json!({"status": "ok", "service": "reranker", "healthy": 1, "total": 1}));

    assert_eq!(get("chat").await.unwrap().status(), StatusCode::NOT_FOUND, "not configured");
    assert_eq!(get("nope").await.unwrap().status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn chat_is_404_when_not_configured_and_ignored_by_readyz() {
    let (u1, _) = spawn_mock(1).await;
    let (gw, report) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&u1])).await;
    assert!(!report.changes.keys().any(|k| k.starts_with("chat")));
    let (status, out) = post_json(&format!("{}/v1/chat/completions", gw.url), json!({"model": "m", "messages": []})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(out["error"]["code"], "model_not_found");
    let resp = reqwest::get(format!("{}/readyz", gw.url)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(!gw.app.pool.load().status().services.keys().any(|k| k.starts_with("chat")));
}

#[tokio::test]
async fn failures_retry_elsewhere_and_mark_unhealthy() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1, &u2], &[&u1], &[&u1])).await;
    m1.mode.store(FAIL, Ordering::Relaxed);
    for _ in 0..4 {
        let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["data"][0]["embedding"][1], json!(2.0));
    }
    let pool = gw.app.pool.load();
    assert_eq!(pool.embedding.backends[0].state(), ai_gateway::backend::BackendState::Unhealthy);
    // 第 4 次起直接送到健康的後端
    let m1_hits = m1.hits.load(Ordering::Relaxed);
    assert!(m1_hits <= 3, "backend 1 got {m1_hits} hits");
    assert_eq!(m2.hits.load(Ordering::Relaxed), 4);
    // 失敗的呼叫不計 items，只記在實際處理成功的後端
    assert_eq!(items(&gw, config::ServiceKind::Embedding), vec![0, 4]);

    // 兩台都壞：502
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(body["error"]["code"], json!("bad_gateway"));
}

#[tokio::test]
async fn client_errors_pass_through_without_retry() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1, &u2], &[&u1], &[&u1])).await;
    m1.mode.store(BAD_REQUEST, Ordering::Relaxed);
    m2.mode.store(BAD_REQUEST, Ordering::Relaxed);
    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": ["a", "b"]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body, json!({"error": "too long"}));
    let (status, _) = post_json(&format!("{}/v1/embeddings", gw.url), json!("not an object")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed) <= 2);
}

#[tokio::test]
async fn reload_swaps_backends_and_lets_inflight_requests_finish() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&u1])).await;

    // 進行中的 request 打在 u1，且很慢
    m1.delay_ms.store(500, Ordering::Relaxed);
    let url = format!("{}/v1/embeddings", gw.url);
    let inflight = tokio::spawn(async move { post_json(&url, json!({"input": "slow"})).await });
    tokio::time::sleep(Duration::from_millis(100)).await;

    // 改成只有 u2 與一台連不上的後端
    let dead = dead_url().await;
    let dir = gw.config_path.parent().unwrap().to_path_buf();
    std::fs::write(&gw.config_path, config_yaml(&dir, &[&u2, &dead], &[&u2], &[&u2])).unwrap();
    let report = gw.app.reload().await.unwrap();
    assert_eq!(report.version, 2);
    assert_eq!(report.changes["embedding"].added, vec![u2.clone(), dead.clone()]);
    assert_eq!(report.changes["embedding"].removed, vec![u1.clone()]);
    assert_eq!(report.disabled.len(), 1);

    let (status, body) = inflight.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["data"][0]["embedding"][1], json!(1.0), "in-flight request finished on the removed backend");

    let before = m1.hits.load(Ordering::Relaxed);
    for _ in 0..3 {
        let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["data"][0]["embedding"][1], json!(2.0));
    }
    assert_eq!(m1.hits.load(Ordering::Relaxed), before);
    assert_eq!(m2.hits.load(Ordering::Relaxed), 3);

    // 設定檔壞掉：保留舊設定
    std::fs::write(&gw.config_path, "server: [").unwrap();
    assert!(gw.app.reload().await.is_err());
    assert_eq!(gw.app.pool.load().version, 2);
}

fn with_fallback(yaml: String, url: &str) -> String {
    with_fallback_on(yaml, "embedding", url)
}

/// 在 `service` 區塊末尾（下一個 service 標題之前）加上 fallback。
fn with_fallback_on(yaml: String, service: &str, url: &str) -> String {
    let block = format!("    fallback:\n      url: \"{url}\"\n      request_timeout_ms: 8000\n");
    let mut out = String::new();
    let mut inside = false;
    for line in yaml.lines() {
        let is_header = line.starts_with("  ") && !line.starts_with("   ") && line.ends_with(':');
        if inside && is_header {
            out.push_str(&block);
            inside = false;
        }
        if is_header && line.trim() == format!("{service}:") {
            inside = true;
        }
        out.push_str(line);
        out.push('\n');
    }
    if inside {
        out.push_str(&block);
    }
    out
}

#[tokio::test]
async fn embedding_falls_back_when_all_backends_fail() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    let (gw, report) = start_gateway(|d| with_fallback(config_yaml(d, &[&u1, &u2], &[&u1], &[&u1]), &fb)).await;
    assert!(report.disabled.is_empty());
    assert_eq!(report.changes["embedding"].added, vec![u1.clone(), u2.clone(), fb.clone()]);
    let url = format!("{}/v1/embeddings", gw.url);

    // 一般後端正常時不使用 fallback
    let (status, _) = post_json(&url, json!({"input": ["a", "b", "c"]})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(mf.hits.load(Ordering::Relaxed), 0);

    // 一台壞：在另一台重試，仍不使用 fallback
    m1.mode.store(FAIL, Ordering::Relaxed);
    let (status, body) = post_json(&url, json!({"input": ["a", "b", "c", "d"]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(mf.hits.load(Ordering::Relaxed), 0);

    // 兩台都壞：失敗的那份改送 fallback，結果依序合併
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, body) = post_json(&url, json!({"input": ["a", "bb", "ccc"]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.iter().map(|d| d["embedding"][0].as_f64().unwrap()).collect::<Vec<_>>(), vec![1.0, 2.0, 3.0]);
    assert!(data.iter().all(|d| d["embedding"][1] == json!(9.0)));

    // 兩台都進入 unhealthy 後，直接送 fallback，不再先打壞掉的後端
    for _ in 0..3 {
        post_json(&url, json!({"input": "x"})).await;
    }
    let pool = gw.app.pool.load();
    assert!(pool.embedding.backends[..2].iter().all(|b| b.state() == ai_gateway::backend::BackendState::Unhealthy));
    let before = m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed);
    let fb_before = mf.hits.load(Ordering::Relaxed);
    let (status, body) = post_json(&url, json!({"input": ["a", "b", "c", "d"]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed), before);
    assert_eq!(mf.hits.load(Ordering::Relaxed), fb_before + 1, "whole request goes to fallback unsplit");
    assert!(pool.status().services["embedding"][2].fallback);

    // fallback 也壞：502
    mf.mode.store(FAIL, Ordering::Relaxed);
    let (status, _) = post_json(&url, json!({"input": "x"})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
}

#[tokio::test]
async fn fallback_serves_when_all_backends_disabled_at_startup() {
    let (fb, mf) = spawn_mock(9).await;
    let dead = dead_url().await;
    let (gw, report) = start_gateway(|d| with_fallback(config_yaml(d, &[&dead], &[&fb], &[&fb]), &fb)).await;
    assert_eq!(report.disabled.len(), 1);
    let resp = reqwest::get(format!("{}/readyz", gw.url)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (status, body) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": ["a", "b"]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["data"][1]["embedding"], json!([1.0, 9.0]));
    assert_eq!(mf.hits.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn rerank_falls_back_with_whole_request() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    let (gw, _) = start_gateway(|d| with_fallback_on(config_yaml(d, &[&u1], &[&u1, &u2], &[&u1]), "reranker", &fb)).await;
    assert!(gw.app.pool.load().embedding.fallback().is_none());
    let url = format!("{}/v2/rerank", gw.url);
    let body = json!({"query": "q", "documents": ["aaa", "a", "aaaaa", "aa"], "top_n": 2});

    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_ne!(out["id"], json!("mock-9"));
    assert_eq!(mf.hits.load(Ordering::Relaxed), 0);

    // 拆分後一份在兩台都失敗：不只補那一份，而是整個 request 改送 fallback（分數尺度不同，不能混排）
    m1.mode.store(FAIL, Ordering::Relaxed);
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["id"], json!("mock-9"), "fallback response passed through unmerged");
    let idx: Vec<u64> = out["results"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
    assert_eq!(idx, vec![2, 0]);
    assert_eq!(mf.hits.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn decision_falls_back_when_backends_unavailable() {
    let (u1, m1) = spawn_mock(1).await;
    let (fb, mf) = spawn_mock(9).await;
    let dead = dead_url().await;
    let (gw, report) = start_gateway(|d| with_fallback_on(config_yaml(d, &[&u1], &[&u1], &[&u1, &dead]), "decision", &fb)).await;
    assert_eq!(report.disabled.len(), 1);
    let url = format!("{}/v1/systemone", gw.url);
    let body = json!({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}});
    let choice = |v: &Value| v["answers"]["backend"]["choice"].as_str().unwrap().to_string();

    let (_, out) = post_json(&url, body.clone()).await;
    assert_eq!(choice(&out), "1");

    // 5xx 不重試、不改送（decision 不保證冪等），原樣回傳；連續失敗後標記 unhealthy
    m1.mode.store(FAIL, Ordering::Relaxed);
    for _ in 0..3 {
        let resp = reqwest::Client::new().post(&url).json(&body).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }
    assert_eq!(mf.hits.load(Ordering::Relaxed), 0);
    // 唯一啟用的後端 unhealthy → 改送 fallback
    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(choice(&out), "9");
    assert_eq!(mf.hits.load(Ordering::Relaxed), 1);
}

/// 在 `services.<service>` 底下加上 `chunking` 設定。
fn with_chunking(yaml: String, service: &str, chunking: &str) -> String {
    let anchor = format!("  {service}:\n");
    yaml.replace(&anchor, &format!("{anchor}    chunking: {chunking}\n"))
}

// 「aaaa一一一一」共 8 個字元，以 4 / 重疊 1 切成「aaaa」「a一一一」「一一一一」；
// 假後端以 byte 數為分數，三段分別是 0.04、0.10、0.12，取最高分應為 0.12（不切則是 16 bytes 的 0.16）
const MIXED: &str = "aaaa一一一一";

#[tokio::test]
async fn rerank_chunking_does_not_forward_top_n_to_sub_requests() {
    let (u1, _m1) = spawn_mock(1).await;
    let (gw, _) = start_gateway(|d| {
        with_chunking(config_yaml(d, &[&u1], &[&u1], &[&u1]), "reranker", "{max_chars: 4, overlap_chars: 1}")
    })
    .await;
    // "aaaaaaa" 切成兩段（各 0.04），加上 "a"（0.01）共 3 段送同一台；
    // 若把 top_n=2 原樣轉給後端，只會回兩段（都屬於 index 0），index 1 就從結果裡消失
    let (status, out) = post_json(
        &format!("{}/v2/rerank", gw.url),
        json!({"query": "q", "documents": ["aaaaaaa", "a"], "top_n": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["results"], json!([{"index": 0, "relevance_score": 0.04}, {"index": 1, "relevance_score": 0.01}]));
}

#[tokio::test]
async fn rerank_chunks_long_documents_and_takes_max() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    let (gw, _) = start_gateway(|d| {
        let yaml = with_fallback_on(config_yaml(d, &[&u1], &[&u1, &u2], &[&u1]), "reranker", &fb);
        with_chunking(yaml, "reranker", "{max_chars: 4, overlap_chars: 1}")
    })
    .await;
    let url = format!("{}/v2/rerank", gw.url);
    let body = json!({"query": "q", "documents": ["aaa", MIXED, "aa", "aaaaaaa"], "top_n": 2, "return_documents": true});
    let resp = reqwest::Client::new().post(&url).header("x-request-id", "log-chunks").json(&body).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let out: Value = resp.json().await.unwrap();
    // top_n 在收回原始 document 之後才套用；document 換回原文
    assert_eq!(
        out["results"],
        json!([
            {"index": 1, "relevance_score": 0.12, "document": {"text": MIXED}},
            {"index": 3, "relevance_score": 0.04, "document": {"text": "aaaaaaa"}}
        ])
    );
    // 1 + 3 + 1 + 2 = 7 段，依權重分給兩台
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (1, 1));
    let f = access_line("log-chunks");
    assert_eq!((f["items"].as_u64(), f["chunks"].as_u64()), (Some(4), Some(7)));
    // 有切段時 items 計的是段數
    assert_eq!(items(&gw, config::ServiceKind::Reranker).iter().sum::<u64>(), 7);

    // 只有一份 document 也會切段、合併
    let (status, out) = post_json(&url, json!({"query": "q", "documents": [MIXED]})).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["results"], json!([{"index": 0, "relevance_score": 0.12}]));

    // 沒有 document 需要切時照舊，access log 不記 chunks
    let resp = reqwest::Client::new()
        .post(&url)
        .header("x-request-id", "log-no-chunks")
        .json(&json!({"query": "q", "documents": ["a", "aa"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(access_line("log-no-chunks").get("chunks").is_none());

    // 兩台都失敗：整個原始 request（未切段）改送 fallback
    m1.mode.store(FAIL, Ordering::Relaxed);
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&url, body).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["id"], json!("mock-9"));
    assert_eq!(out["results"][0]["relevance_score"], json!(0.16));
    assert_eq!(mf.hits.load(Ordering::Relaxed), 1);
    // fallback 收原始 request，記原始 document 數
    assert_eq!(items(&gw, config::ServiceKind::Reranker)[2], 4);
}

/// 在設定檔末尾（`services` 底下）加上 `decision_reranker` 區塊。
fn with_decision_reranker(yaml: String, body: &str) -> String {
    format!("{yaml}  decision_reranker:\n{body}")
}

#[tokio::test]
async fn decision_rerank_judges_each_document_and_sorts() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| {
        with_decision_reranker(config_yaml(d, &[&u1], &[&u1], &[&u1, &u2]), "    max_document_chars: 4\n")
    })
    .await;
    let url = format!("{}/decision/v2/rerank", gw.url);
    let docs = json!(["aaa", "a", "aaaaaaaa", {"text": "aa"}]);
    let (status, out) = post_json(&url, json!({"query": "q", "documents": docs, "top_n": 3})).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    // 第 3 份截斷到 4 個字元後才判斷，回傳的 document 仍是原文
    assert_eq!(
        out["results"],
        json!([
            {"index": 2, "relevance_score": 0.04, "document": {"text": "aaaaaaaa"}},
            {"index": 0, "relevance_score": 0.03, "document": {"text": "aaa"}},
            {"index": 3, "relevance_score": 0.02, "document": {"text": "aa"}}
        ])
    );
    assert_eq!(out["usage"], json!({"prompt_tokens": 40}));
    // 每份 document 一個 decision 呼叫，依權重分到兩台
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (2, 2));

    let (status, out) = post_json(&url, json!({"query": "q", "documents": []})).await;
    assert_eq!((status, out["results"].clone()), (StatusCode::OK, json!([])));
    let (status, _) = post_json(&url, json!({"query": "q", "documents": [1]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // 一般 rerank 端點不受影響
    let (status, _) = post_json(&format!("{}/v2/rerank", gw.url), json!({"query": "q", "documents": ["a"]})).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn decision_rerank_is_404_when_not_configured() {
    let (u1, _) = spawn_mock(1).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&u1])).await;
    let (status, out) = post_json(&format!("{}/decision/v2/rerank", gw.url), json!({"query": "q", "documents": ["a"]})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(out["message"].as_str().unwrap().contains("not configured"));
}

#[tokio::test]
async fn decision_rerank_limits_concurrency() {
    let (u1, m1) = spawn_mock(1).await;
    m1.delay_ms.store(50, Ordering::Relaxed);
    let (gw, _) = start_gateway(|d| {
        with_decision_reranker(config_yaml(d, &[&u1], &[&u1], &[&u1]), "    max_concurrency: 2\n    max_documents: 6\n")
    })
    .await;
    let url = format!("{}/decision/v2/rerank", gw.url);
    let (status, out) = post_json(&url, json!({"query": "q", "documents": ["a", "b", "c", "d", "e", "f"]})).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(m1.hits.load(Ordering::Relaxed), 6);
    assert_eq!(m1.peak.load(Ordering::SeqCst), 2);

    let (status, out) = post_json(&url, json!({"query": "q", "documents": vec!["a"; 7]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(out["message"].as_str().unwrap().contains("too many documents"));
}

#[tokio::test]
async fn decision_rerank_falls_back_with_whole_request() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    let yaml = |d: &std::path::Path, extra: &str| {
        with_decision_reranker(with_fallback_on(config_yaml(d, &[&u1], &[&u1], &[&u1, &u2]), "decision", &fb), extra)
    };
    let (gw, _) = start_gateway(|d| yaml(d, "    max_concurrency: 1\n")).await;
    let url = format!("{}/decision/v2/rerank", gw.url);
    let body = json!({"query": "q", "documents": ["aaa", "a", "aa"]});

    // 只有一台壞：該筆在另一台重試，不用 fallback
    m1.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["model"], json!("mock-2"));
    assert_eq!(mf.hits.load(Ordering::Relaxed), 0);

    // 兩台都壞：不只補失敗那筆，整個 request 改送 fallback（分數不能混排）
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["model"], json!("mock-9"));
    let idx: Vec<u64> = out["results"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
    assert_eq!(idx, vec![0, 2, 1]);
    assert_eq!(mf.hits.load(Ordering::Relaxed), 3);

    // use_fallback: false 時直接回錯誤
    let (gw, _) = start_gateway(|d| yaml(d, "    use_fallback: false\n")).await;
    m1.mode.store(FAIL, Ordering::Relaxed);
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&format!("{}/decision/v2/rerank", gw.url), body).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{out}");
    assert!(out["message"].is_string());
    assert_eq!(mf.hits.load(Ordering::Relaxed), 3);
}

#[tokio::test]
async fn decision_rerank_chunks_long_documents_and_takes_max() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    let (gw, _) = start_gateway(|d| {
        let yaml = with_fallback_on(config_yaml(d, &[&u1], &[&u1], &[&u1, &u2]), "decision", &fb);
        with_decision_reranker(yaml, "    chunking: {max_chars: 4, overlap_chars: 1}\n")
    })
    .await;
    let url = format!("{}/decision/v2/rerank", gw.url);
    let body = json!({"query": "q", "documents": ["aaa", MIXED, "a"]});
    let (status, out) = post_json(&url, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(
        out["results"],
        json!([
            {"index": 1, "relevance_score": 0.12, "document": {"text": MIXED}},
            {"index": 0, "relevance_score": 0.03, "document": {"text": "aaa"}},
            {"index": 2, "relevance_score": 0.01, "document": {"text": "a"}}
        ])
    );
    // 1 + 3 + 1 = 5 段，每段一個 decision 呼叫
    assert_eq!(m1.hits.load(Ordering::Relaxed) + m2.hits.load(Ordering::Relaxed), 5);
    assert_eq!(out["usage"], json!({"prompt_tokens": 50}));

    // 兩台都失敗：fallback 也照樣切段
    m1.mode.store(FAIL, Ordering::Relaxed);
    m2.mode.store(FAIL, Ordering::Relaxed);
    let (status, out) = post_json(&url, body).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["model"], json!("mock-9"));
    assert_eq!(out["results"][0], json!({"index": 1, "relevance_score": 0.12, "document": {"text": MIXED}}));
    assert_eq!(mf.hits.load(Ordering::Relaxed), 5);
}

/// 在 `services.<service>` 底下的某個後端加上 `max_input_chars`。
fn with_limit(yaml: String, service: &str, url: &str, limit: usize) -> String {
    let start = yaml.find(&format!("  {service}:\n")).unwrap();
    let entry = format!("- url: \"{url}\"");
    let at = start + yaml[start..].find(&entry).unwrap() + entry.len();
    format!("{}\n        max_input_chars: {limit}{}", &yaml[..at], &yaml[at..])
}

#[tokio::test]
async fn decision_skips_backends_whose_input_limit_is_too_small() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| with_limit(config_yaml(d, &[&u1], &[&u1], &[&u1, &u2]), "decision", &u1, 20)).await;
    let url = format!("{}/v1/systemone", gw.url);
    // 字元數 = state + "noul" + "?"
    let body = |state: &str| json!({"state": state, "questions": {"q": {"type": "noul", "instructions": "?"}}});
    let choice = |v: &Value| v["answers"]["backend"]["choice"].as_str().unwrap().to_string();
    let mut seen = Vec::new();
    for _ in 0..2 {
        seen.push(choice(&post_json(&url, body("s")).await.1));
    }
    seen.sort();
    assert_eq!(seen, ["1", "2"]);
    // 16 + 5 = 21 字元：超過後端 1 的上限，只送後端 2
    for _ in 0..4 {
        assert_eq!(choice(&post_json(&url, body(&"一".repeat(16))).await.1), "2");
    }
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (1, 5));

    // 所有後端都放不下 → 400，不送出
    let (gw, _) = start_gateway(|d| with_limit(config_yaml(d, &[&u1], &[&u1], &[&u1]), "decision", &u1, 20)).await;
    let (status, out) = post_json(&format!("{}/v1/systemone", gw.url), body(&"a".repeat(16))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(out["error"].as_str().unwrap().contains("input too long: 21 characters"), "{out}");
    assert_eq!(m1.hits.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn decision_rerank_routes_long_chunks_by_input_limit() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, mf) = spawn_mock(9).await;
    // 每段字元數 = "Query: q\n\nDocument: "（20）+ document + "noul" + "?" = 25 + document
    let rr = "    instructions: \"?\"\n";
    let (gw, _) = start_gateway(|d| {
        with_decision_reranker(with_limit(config_yaml(d, &[&u1], &[&u1], &[&u1, &u2]), "decision", &u1, 30), rr)
    })
    .await;
    let url = format!("{}/decision/v2/rerank", gw.url);
    let long = ["a".repeat(10), "b".repeat(10), "c".repeat(10)];
    let (status, _) = post_json(&url, json!({"query": "q", "documents": long})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (0, 3));
    let (status, _) = post_json(&url, json!({"query": "q", "documents": ["a", "b", "c", "d"]})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!((m1.hits.load(Ordering::Relaxed), m2.hits.load(Ordering::Relaxed)), (2, 5));

    // 只有放不下的一般後端：有 fallback 時整個 request 改送 fallback，沒有則 400
    let (gw, _) = start_gateway(|d| {
        let yaml = with_limit(config_yaml(d, &[&u1], &[&u1], &[&u1]), "decision", &u1, 30);
        with_decision_reranker(with_fallback_on(yaml, "decision", &fb), rr)
    })
    .await;
    let (status, out) = post_json(&format!("{}/decision/v2/rerank", gw.url), json!({"query": "q", "documents": ["a", long[0]]})).await;
    assert_eq!(status, StatusCode::OK, "{out}");
    assert_eq!(out["model"], json!("mock-9"));
    assert_eq!((m1.hits.load(Ordering::Relaxed), mf.hits.load(Ordering::Relaxed)), (2, 2));
    let (gw, _) = start_gateway(|d| with_decision_reranker(with_limit(config_yaml(d, &[&u1], &[&u1], &[&u1]), "decision", &u1, 30), rr)).await;
    let (status, out) = post_json(&format!("{}/decision/v2/rerank", gw.url), json!({"query": "q", "documents": [long[0]]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{out}");
    assert!(out["message"].as_str().unwrap().contains("input too long: 35 characters"), "{out}");
}

/// 收集 tracing 輸出（JSON），供檢查 access log。
#[derive(Clone, Default)]
struct LogBuf(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// 全域 subscriber 在第一個 gateway 啟動前裝好（scoped subscriber 收不到其他測試已快取的 callsite）。
fn logs() -> &'static LogBuf {
    static LOGS: std::sync::OnceLock<LogBuf> = std::sync::OnceLock::new();
    LOGS.get_or_init(|| {
        let buf = LogBuf::default();
        let writer = buf.clone();
        tracing_subscriber::fmt().json().with_writer(move || writer.clone()).init();
        buf
    })
}

/// 並行的測試共用同一份 log，以 request id 篩選。access log 在回應 body 傳完後才寫，稍等一下。
fn access_line(request_id: &str) -> Value {
    let mut lines = Vec::new();
    for _ in 0..100 {
        let text = String::from_utf8(logs().0.lock().unwrap().clone()).unwrap();
        lines = text
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|v| v["target"] == "access" && v["fields"]["request_id"] == request_id)
            .collect();
        if !lines.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(lines.len(), 1, "{request_id}: {lines:?}");
    lines[0]["fields"].clone()
}

/// access log 的 `usage`（JSON 字串）解析回物件。
fn access_usage(request_id: &str) -> Value {
    match &access_line(request_id)["usage"] {
        Value::String(s) => serde_json::from_str(s).unwrap(),
        other => other.clone(),
    }
}

#[tokio::test]
async fn access_log_records_backend_usage() {
    let (u1, _m1) = spawn_mock(1).await;
    let (u2, _m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| with_chat(config_yaml(d, &[&u1, &u2], &[&u1], &[&u1]), &[&u1])).await;
    let send = |path: &str, id: &str, body: Value| {
        let req = reqwest::Client::new().post(format!("{}{path}", gw.url)).header("x-request-id", id).json(&body);
        async move { req.send().await.unwrap().text().await.unwrap() }
    };

    // 拆給兩台：各回 usage，加總後記錄
    send("/v1/embeddings", "usage-emb", json!({"input": ["a", "b", "c"]})).await;
    assert_eq!(access_usage("usage-emb"), json!({"prompt_tokens": 3, "total_tokens": 3}));

    // decision 串流轉發：從 JSON body 取出 usage，欄位原樣保留
    let q = json!({"state": "Document: abc", "questions": {"relevant": {"type": "noul", "instructions": "?"}}});
    send("/v1/systemone", "usage-decision", q).await;
    assert_eq!(access_usage("usage-decision"), json!({"input_tokens": 10}));

    // 沒有 usage 的回應不記錄此欄位
    send("/v1/systemone", "usage-none", json!({"state": "s", "questions": {}})).await;
    assert!(access_line("usage-none").get("usage").is_none());

    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    send("/v1/chat/completions", "usage-chat", chat.clone()).await;
    assert_eq!(access_usage("usage-chat"), json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}));
    assert_eq!((access_line("usage-chat")["service"].clone(), access_line("usage-chat")["group"].clone()), (json!("chat"), json!("main")));

    // SSE：取最後一個非 null 的 usage；client 沒要 usage 時後端不回，也就不記錄
    let mut stream = chat.clone();
    stream["stream"] = json!(true);
    send("/v1/chat/completions", "usage-sse-none", stream.clone()).await;
    assert!(access_line("usage-sse-none").get("usage").is_none());
    stream["stream_options"] = json!({"include_usage": true});
    let text = send("/v1/chat/completions", "usage-sse", stream).await;
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    let f = access_line("usage-sse");
    assert_eq!(access_usage("usage-sse"), json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}));
    assert!(f["total_ms"].as_f64().unwrap() >= f["duration_ms"].as_f64().unwrap());
}

#[tokio::test]
async fn access_log_records_each_request_with_backends() {
    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (fb, _mf) = spawn_mock(9).await;
    let (gw, _) = start_gateway(|d| with_fallback(config_yaml(d, &[&u1, &u2], &[&u1], &[&u1]), &fb)).await;
    let send = |path: &str, id: &str, body: Value| {
        reqwest::Client::new().post(format!("{}{path}", gw.url)).header("x-request-id", id).json(&body).send()
    };

    let resp = send("/v1/embeddings", "log-ok", json!({"input": ["a", "b", "c"]})).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health = reqwest::Client::new().get(format!("{}/healthz", gw.url)).header("x-request-id", "log-health");
    health.send().await.unwrap();
    m1.mode.store(FAIL, Ordering::Relaxed);
    m2.mode.store(FAIL, Ordering::Relaxed);
    let resp = send("/v1/embeddings", "log-fallback", json!({"input": "x"})).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = send("/v1/systemone", "log-decision", json!({"state": "s", "questions": {}})).await.unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let f = access_line("log-ok");
    assert_eq!(f["client"], "127.0.0.1");
    assert_eq!((f["method"].as_str(), f["path"].as_str(), f["status"].as_u64()), (Some("POST"), Some("/v1/embeddings"), Some(200)));
    assert_eq!(f["items"], 3);
    assert_eq!(f["service"], "embedding");
    assert_eq!(f["fallback"], false);
    let backends = f["backends"].as_str().unwrap();
    assert!(backends.contains(&format!("{u1} 200")) && backends.contains(&format!("{u2} 200")), "{backends}");
    assert!(f["duration_ms"].as_f64().unwrap() >= 0.0);

    // 兩台都失敗後改送 fallback：依序記錄每次嘗試
    let f = access_line("log-fallback");
    assert_eq!(f["fallback"], true);
    let backends = f["backends"].as_str().unwrap();
    assert!(backends.ends_with(&format!("{fb} 200")), "{backends}");
    assert_eq!(backends.matches(" 500").count(), 2, "{backends}");

    let f = access_line("log-decision");
    assert_eq!(f["status"], 500);
    assert_eq!(f["backends"], format!("{u1} 500"));
    assert_eq!(f["service"], "decision");
    assert!(f.get("items").is_none());

    // 健康檢查不記錄
    let text = String::from_utf8(logs().0.lock().unwrap().clone()).unwrap();
    assert!(!text.contains("log-health"));
}

#[tokio::test]
async fn control_reset_zeroes_stats_and_shutdown_starts_draining() {
    use ai_gateway::control::{self, Command};

    let (u1, _m1) = spawn_mock(1).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1], &[&u1], &[&u1])).await;
    let socket = gw._dir.path().join("control.sock");
    tokio::spawn(control::serve(control::bind(&socket).unwrap(), gw.app.clone()));

    let (status, _) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
    assert_eq!(status, StatusCode::OK);
    let requests = |s: &ai_gateway::backend::PoolStatus| s.services["embedding"][0].requests;
    let reply = control::send(&socket, &Command::Status).await.unwrap();
    assert!(requests(reply.status.as_ref().unwrap()) > 0);
    // 未設定 name 時預設為 url
    let b = &reply.status.as_ref().unwrap().services["embedding"][0];
    assert_eq!(b.name, b.url);

    let reply = control::send(&socket, &Command::Reset).await.unwrap();
    assert!(reply.ok);
    assert_eq!(requests(reply.status.as_ref().unwrap()), 0);
    assert_eq!(reply.status.as_ref().unwrap().services["embedding"][0].items, 0);
    let stats = &gw.app.pool.load().embedding.backends[0].stats;
    assert_eq!(stats.latency_count.load(Ordering::Relaxed), 0);

    // 歸零後繼續累計
    post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
    let reply = control::send(&socket, &Command::Status).await.unwrap();
    assert_eq!(requests(reply.status.as_ref().unwrap()), 1);

    let reply = control::send(&socket, &Command::Shutdown).await.unwrap();
    assert!(reply.ok);
    assert!(gw.app.draining.load(Ordering::Relaxed));
    let resp = reqwest::get(format!("{}/healthz", gw.url)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn backend_name_appears_in_status() {
    let (u1, _m1) = spawn_mock(1).await;
    let (u2, _m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| {
        config_yaml(d, &[&u1, &u2], &[&u1], &[&u1]).replacen(&format!("- url: \"{u1}\""), &format!("- url: \"{u1}\"\n        name: gpu-1"), 1)
    })
    .await;
    let status = gw.app.pool.load().status();
    let emb = &status.services["embedding"];
    assert_eq!((emb[0].name.as_str(), emb[0].url.as_str()), ("gpu-1", u1.as_str()));
    assert_eq!(emb[1].name, u2);
    // /admin/backends 與 status 共用同一份資料，序列化後帶有 name
    let v = serde_json::to_value(&status).unwrap();
    assert_eq!(v["services"]["embedding"][0]["name"], json!("gpu-1"));
}

#[tokio::test]
async fn control_disable_backend_until_reload() {
    use ai_gateway::backend::BackendState;
    use ai_gateway::config::ServiceKind;
    use ai_gateway::control::{self, Command};

    let (u1, m1) = spawn_mock(1).await;
    let (u2, m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| {
        config_yaml(d, &[&u1, &u2], &[&u1], &[&u1]).replacen(&format!("- url: \"{u1}\""), &format!("- url: \"{u1}\"\n        name: gpu-1"), 1)
    })
    .await;
    let socket = gw._dir.path().join("control.sock");
    tokio::spawn(control::serve(control::bind(&socket).unwrap(), gw.app.clone()));
    let state = |kind: ServiceKind, i: usize| gw.app.pool.load().service(kind.as_str()).unwrap().backends[i].state();
    let send = |cmd: Command| {
        let socket = socket.clone();
        async move { control::send(&socket, &cmd).await.unwrap() }
    };

    // 以 name 停用，只影響 embedding（name 只設在 embedding）
    let reply = send(Command::Disable { backend: "gpu-1".into(), service: None }).await;
    assert!(reply.ok, "{:?}", reply.error);
    assert_eq!(reply.messages.len(), 1);
    assert_eq!(state(ServiceKind::Embedding, 0), BackendState::Disabled);
    assert_eq!(state(ServiceKind::Reranker, 0), BackendState::Enabled);
    let st = gw.app.pool.load().status();
    assert_eq!(st.services["embedding"][0].reason.as_deref(), Some("disabled manually"));

    // 之後的 request 全部送到 u2
    let before = m1.hits.load(Ordering::Relaxed);
    for _ in 0..4 {
        let (status, _) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
        assert_eq!(status, StatusCode::OK);
    }
    assert_eq!(m1.hits.load(Ordering::Relaxed), before);
    assert!(m2.hits.load(Ordering::Relaxed) >= 4);

    // 以 url 停用並限定 service；service 無可用後端時警告
    let reply = send(Command::Disable { backend: u1.clone(), service: Some(ServiceKind::Reranker.to_string()) }).await;
    assert_eq!(reply.messages.len(), 1);
    assert!(reply.warnings.iter().any(|w| w.contains("all reranker backends")));
    assert_eq!(state(ServiceKind::Decision, 0), BackendState::Enabled);
    let resp = reqwest::get(format!("{}/readyz", gw.url)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    // 未指定 service 時套用到所有符合者；已停用的標示 already
    let reply = send(Command::Disable { backend: u1.clone(), service: None }).await;
    assert_eq!(reply.messages.len(), 3);
    assert!(reply.messages[0].contains("already disabled"));
    assert!(!reply.warnings.iter().any(|w| w.contains("all embedding")));
    assert_eq!(state(ServiceKind::Decision, 0), BackendState::Disabled);

    // reload 重新探測，探測通過即恢復
    gw.app.reload().await.unwrap();
    for kind in [ServiceKind::Embedding, ServiceKind::Reranker, ServiceKind::Decision] {
        assert_eq!(state(kind, 0), BackendState::Enabled);
    }

    // 以 status 的編號停用：service 依名稱排序（decision, embedding, reranker），embedding 的第二台是 #3
    let st = gw.app.pool.load().status();
    let ids: Vec<u32> = ["decision", "embedding", "reranker"].iter().flat_map(|s| st.services[*s].iter().map(|b| b.id)).collect();
    assert_eq!(ids, vec![1, 2, 3, 4]);
    assert_eq!(st.services["embedding"][1].url, u2);
    let reply = send(Command::Disable { backend: "3".into(), service: None }).await;
    assert!(reply.ok);
    assert_eq!(reply.messages.len(), 1);
    assert!(reply.messages[0].starts_with("#3 "));
    assert_eq!(state(ServiceKind::Embedding, 1), BackendState::Disabled);
    assert_eq!(state(ServiceKind::Embedding, 0), BackendState::Enabled);
    // 編號與 --service 不符時找不到
    let reply = send(Command::Disable { backend: "1".into(), service: Some(ServiceKind::Embedding.to_string()) }).await;
    assert!(!reply.ok);
    assert!(reply.error.unwrap().contains("no backend #1 in embedding"));

    // 找不到時回錯誤
    let reply = send(Command::Disable { backend: "nope".into(), service: None }).await;
    assert!(!reply.ok);
    assert!(reply.error.unwrap().contains("no backend"));
    let reply = send(Command::Disable { backend: "99".into(), service: None }).await;
    assert!(!reply.ok);
}

#[tokio::test]
async fn control_enable_backend_after_probe_timeout() {
    use ai_gateway::backend::BackendState;
    use ai_gateway::config::ServiceKind;
    use ai_gateway::control::{self, Command};

    let (u1, m1) = spawn_mock(1).await;
    let (u2, _m2) = spawn_mock(2).await;
    let (gw, _) = start_gateway(|d| config_yaml(d, &[&u1, &u2], &[&u1], &[&u1])).await;
    let socket = gw._dir.path().join("control.sock");
    tokio::spawn(control::serve(control::bind(&socket).unwrap(), gw.app.clone()));
    let state = |kind: ServiceKind, i: usize| gw.app.pool.load().service(kind.as_str()).unwrap().backends[i].state();
    let send = |cmd: Command| {
        let socket = socket.clone();
        async move { control::send(&socket, &cmd).await.unwrap() }
    };

    // reload 時 u1 排隊過久，探測逾時（probe timeout 1 秒）而被停用
    m1.delay_ms.store(1500, Ordering::Relaxed);
    let report = gw.app.reload().await.unwrap();
    assert_eq!(report.disabled.len(), 3);
    assert_eq!(state(ServiceKind::Embedding, 0), BackendState::Disabled);
    m1.delay_ms.store(0, Ordering::Relaxed);

    // 強制啟用 embedding 的 u1：探測失敗被忽略，之後的 request 會分派給它
    let reply = send(Command::Enable { backend: u1.clone(), service: Some(ServiceKind::Embedding.to_string()) }).await;
    assert!(reply.ok, "{:?}", reply.error);
    assert_eq!(reply.messages.len(), 1);
    assert!(reply.messages[0].ends_with(" enabled"), "{}", reply.messages[0]);
    assert_eq!(state(ServiceKind::Embedding, 0), BackendState::Enabled);
    assert_eq!(state(ServiceKind::Reranker, 0), BackendState::Disabled);
    assert_eq!(gw.app.pool.load().status().services["embedding"][0].reason, None);
    let before = m1.hits.load(Ordering::Relaxed);
    for _ in 0..4 {
        let (status, _) = post_json(&format!("{}/v1/embeddings", gw.url), json!({"input": "x"})).await;
        assert_eq!(status, StatusCode::OK);
    }
    assert!(m1.hits.load(Ordering::Relaxed) > before);

    // 未指定 service 時套用到所有符合者；已啟用的標示 already
    let reply = send(Command::Enable { backend: u1.clone(), service: None }).await;
    assert_eq!(reply.messages.len(), 3);
    assert!(reply.messages[0].contains("already enabled") || reply.messages[1].contains("already enabled"));
    for kind in [ServiceKind::Embedding, ServiceKind::Reranker, ServiceKind::Decision] {
        assert_eq!(state(kind, 0), BackendState::Enabled);
    }

    // 手動停用後也可用 enable 解除
    send(Command::Disable { backend: u2.clone(), service: None }).await;
    assert_eq!(state(ServiceKind::Embedding, 1), BackendState::Disabled);
    let reply = send(Command::Enable { backend: u2.clone(), service: None }).await;
    assert!(reply.messages[0].ends_with(" enabled"));
    assert_eq!(state(ServiceKind::Embedding, 1), BackendState::Enabled);

    // 找不到時回錯誤
    let reply = send(Command::Enable { backend: "nope".into(), service: None }).await;
    assert!(!reply.ok);
}
