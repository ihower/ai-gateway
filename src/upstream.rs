//! 呼叫後端、重試與錯誤轉換（SPEC §8.3–§8.5）。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use serde_json::json;

use crate::backend::{Backend, ServicePool, now_ms};

pub const REQUEST_ID: &str = "x-request-id";

/// 估計輸入長度：所有 JSON 字串值（不含 key）的字元數總和，用於比對後端的 `max_input_chars`。
/// 不做 tokenize：多數 tokenizer 下一個 token 至少一個字元（中文約 1、英文約 4），字元數大致是 token 數的上界。
pub fn text_chars(v: &serde_json::Value) -> usize {
    match v {
        serde_json::Value::String(s) => s.chars().count(),
        serde_json::Value::Array(a) => a.iter().map(text_chars).sum(),
        serde_json::Value::Object(o) => o.values().map(text_chars).sum(),
        _ => 0,
    }
}

/// request body 的 `text_chars`；service 沒有後端設定上限時不解析（回 0）。無法解析的 JSON 也回 0，交由後端回錯。
pub fn body_chars(svc: &ServicePool, body: &[u8]) -> usize {
    if !svc.has_input_limits() {
        return 0;
    }
    serde_json::from_slice::<serde_json::Value>(body).map(|v| text_chars(&v)).unwrap_or(0)
}

/// 從 client request 帶到後端的 header，以及記錄這個 request 呼叫過哪些後端。
#[derive(Clone, Default)]
pub struct Forward {
    pub authorization: Option<HeaderValue>,
    pub request_id: Option<HeaderValue>,
    pub log: CallLog,
}

impl Forward {
    pub fn new(headers: &HeaderMap, log: CallLog) -> Self {
        Forward {
            authorization: headers.get(header::AUTHORIZATION).cloned(),
            request_id: headers.get(REQUEST_ID).cloned(),
            log,
        }
    }
}

/// 一個 client request 對後端的每次呼叫與結果，由 access log 輸出。
#[derive(Clone, Default)]
pub struct CallLog(Arc<Mutex<CallLogInner>>);

#[derive(Default)]
struct CallLogInner {
    group: Option<String>,
    items: Option<usize>,
    chunks: Option<usize>,
    attempts: Vec<(String, String)>,
    fallback: bool,
    usage: Option<serde_json::Value>,
}

/// access log 的摘要。
pub struct CallSummary {
    /// chat 群組
    pub group: Option<String>,
    pub items: Option<usize>,
    pub chunks: Option<usize>,
    /// 「後端 結果」以逗號串接
    pub backends: String,
    pub fallback: bool,
    /// 各次成功後端呼叫回應中的 `usage` 數值加總（欄位依後端而定），沒有則為 `None`
    pub usage: Option<serde_json::Value>,
}

impl CallLog {
    pub fn set_group(&self, group: &str) {
        self.0.lock().unwrap().group = Some(group.to_string());
    }

    pub fn set_items(&self, n: usize) {
        self.0.lock().unwrap().items = Some(n);
    }

    /// rerank 切段後實際送出算分的段數（有文件被切開時才記錄）。
    pub fn set_chunks(&self, n: usize) {
        self.0.lock().unwrap().chunks = Some(n);
    }

    fn record(&self, backend: &Backend, outcome: String) {
        let mut inner = self.0.lock().unwrap();
        inner.fallback |= backend.fallback;
        inner.attempts.push((backend.url.clone(), outcome));
    }

    /// 改寫該後端最近一次呼叫的結果（2xx 但回應無法解析）。
    fn amend(&self, backend: &Backend, outcome: String) {
        let mut inner = self.0.lock().unwrap();
        if let Some(a) = inner.attempts.iter_mut().rev().find(|(url, _)| *url == backend.url) {
            a.1 = outcome;
        }
    }

    /// 累加一次後端回應的 `usage`（物件才算；`null` 或其他型別忽略）。
    pub fn add_usage(&self, usage: &serde_json::Value) {
        if !usage.is_object() {
            return;
        }
        let mut inner = self.0.lock().unwrap();
        match inner.usage.as_mut() {
            Some(total) => crate::api::sum_numbers(total, usage),
            None => inner.usage = Some(usage.clone()),
        }
    }

    pub fn summary(&self) -> CallSummary {
        let inner = self.0.lock().unwrap();
        let backends = inner.attempts.iter().map(|(url, outcome)| format!("{url} {outcome}")).collect::<Vec<_>>().join(", ");
        CallSummary { group: inner.group.clone(), items: inner.items, chunks: inner.chunks, backends, fallback: inner.fallback, usage: inner.usage.clone() }
    }
}

#[derive(Debug)]
pub enum CallError {
    Connect(String),
    Timeout,
    /// 後端回非 2xx。
    Status { status: StatusCode, content_type: Option<HeaderValue>, body: Bytes },
    /// 後端回 2xx 但內容無法解析。
    Invalid(String),
    Other(String),
}

impl CallError {
    /// 連線錯誤、逾時、5xx 與無效回應算後端失敗，可改送其他後端；4xx 是 client 的問題。
    pub fn is_backend_failure(&self) -> bool {
        match self {
            CallError::Status { status, .. } => status.is_server_error(),
            _ => true,
        }
    }

    pub fn reason(&self) -> String {
        match self {
            CallError::Connect(e) => format!("connect failed: {e}"),
            CallError::Timeout => "timeout".to_string(),
            CallError::Status { status, .. } => format!("HTTP {}", status.as_u16()),
            CallError::Invalid(e) => format!("invalid response: {e}"),
            CallError::Other(e) => e.clone(),
        }
    }
}

pub fn classify(e: &reqwest::Error) -> CallError {
    if e.is_timeout() {
        CallError::Timeout
    } else if e.is_connect() {
        CallError::Connect(root_cause(e))
    } else {
        CallError::Other(root_cause(e))
    }
}

fn root_cause(e: &(dyn std::error::Error + 'static)) -> String {
    let mut cur = e;
    while let Some(next) = cur.source() {
        cur = next;
    }
    cur.to_string()
}

#[derive(Debug)]
pub enum GatewayError {
    BadRequest(String),
    NoBackend,
    /// 輸入超過所有可用後端的 `max_input_chars`。
    InputTooLong(usize),
    Upstream(CallError),
}

impl From<CallError> for GatewayError {
    fn from(e: CallError) -> Self {
        GatewayError::Upstream(e)
    }
}

/// 錯誤回應的格式依 API 而定。
#[derive(Clone, Copy)]
pub enum Flavor {
    OpenAi,
    Cohere,
    Plain,
}

impl GatewayError {
    pub fn into_response(self, flavor: Flavor) -> Response {
        let (status, message) = match self {
            GatewayError::Upstream(CallError::Status { status, content_type, body }) if status.is_client_error() => {
                // 後端的 4xx 原樣回傳
                let mut resp = Response::new(Body::from(body));
                *resp.status_mut() = status;
                if let Some(ct) = content_type {
                    resp.headers_mut().insert(header::CONTENT_TYPE, ct);
                }
                return resp;
            }
            GatewayError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            GatewayError::NoBackend => (StatusCode::SERVICE_UNAVAILABLE, "no available backend".to_string()),
            GatewayError::InputTooLong(chars) => {
                (StatusCode::BAD_REQUEST, format!("input too long: {chars} characters exceeds max_input_chars of every available backend"))
            }
            GatewayError::Upstream(CallError::Timeout) => (StatusCode::GATEWAY_TIMEOUT, "backend timed out".to_string()),
            GatewayError::Upstream(e) => (StatusCode::BAD_GATEWAY, format!("backend error: {}", e.reason())),
        };
        let body = match flavor {
            Flavor::OpenAi => {
                let (kind, code) = match status {
                    StatusCode::BAD_REQUEST => ("invalid_request_error", "bad_request"),
                    StatusCode::SERVICE_UNAVAILABLE => ("upstream_error", "service_unavailable"),
                    StatusCode::GATEWAY_TIMEOUT => ("upstream_error", "gateway_timeout"),
                    _ => ("upstream_error", "bad_gateway"),
                };
                json!({"error": {"message": message, "type": kind, "code": code}})
            }
            Flavor::Cohere => json!({"message": message}),
            Flavor::Plain => json!({"error": message}),
        };
        (status, axum::Json(body)).into_response()
    }
}

pub struct Buffered {
    pub status: StatusCode,
    pub content_type: Option<HeaderValue>,
    pub body: Bytes,
}

fn request(svc: &ServicePool, idx: usize, path: &str, body: Bytes, fwd: &Forward) -> reqwest::RequestBuilder {
    let backend = &svc.backends[idx];
    let mut req = svc
        .client
        .post(format!("{}{}", backend.url, path))
        .timeout(Duration::from_millis(backend.request_timeout_ms.unwrap_or(svc.tuning.request_timeout_ms)))
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);
    if let Some(v) = &fwd.authorization {
        req = req.header(header::AUTHORIZATION, v.clone());
    }
    if let Some(v) = &fwd.request_id {
        req = req.header(REQUEST_ID, v.clone());
    }
    req
}

/// 對單一後端送出並讀完整個回應。
pub async fn call_once(svc: &ServicePool, idx: usize, path: &str, body: Bytes, fwd: &Forward) -> Result<Buffered, CallError> {
    let backend = &svc.backends[idx];
    let _guard = backend.start_call();
    let started = now_ms();
    let result = async {
        let resp = request(svc, idx, path, body, fwd).send().await.map_err(|e| classify(&e))?;
        let status = resp.status();
        let content_type = resp.headers().get(header::CONTENT_TYPE).cloned();
        let body = resp.bytes().await.map_err(|e| classify(&e))?;
        if status.is_success() {
            Ok(Buffered { status, content_type, body })
        } else {
            Err(CallError::Status { status, content_type, body })
        }
    }
    .await;
    match &result {
        Err(CallError::Timeout) => backend.record_timeout(&svc.tuning, started),
        Err(e) if e.is_backend_failure() => backend.record_failure(&svc.tuning, &e.reason()),
        _ => backend.record_success(),
    }
    if let Ok(buf) = &result
        && let Some(usage) = response_usage(&buf.body)
    {
        fwd.log.add_usage(&usage);
    }
    let outcome = match &result {
        Ok(buf) => buf.status.as_u16().to_string(),
        Err(CallError::Status { status, .. }) => status.as_u16().to_string(),
        Err(e) => e.reason(),
    };
    fwd.log.record(backend, outcome);
    result
}

/// 送出並在後端失敗時改送其他後端，最多 `max_retries` 次（embedding / rerank 為冪等運算）；
/// `use_fallback` 時，一般後端都失敗後若有 fallback 再送一次（不計入 `max_retries`）。
/// `parse` 檢查 2xx 回應；檢查失敗視同後端失敗。成功時把 `items` 記到實際處理的後端。
/// 重試只挑輸入上限容得下 `chars` 個字元的後端（0 = 不檢查）。
#[allow(clippy::too_many_arguments)]
pub async fn call_with_retry<T>(
    svc: &ServicePool,
    first: usize,
    path: &str,
    body: Bytes,
    items: usize,
    chars: usize,
    fwd: &Forward,
    use_fallback: bool,
    parse: impl Fn(Buffered) -> Result<T, String>,
) -> Result<T, CallError> {
    let mut tried = vec![first];
    let mut idx = first;
    loop {
        let err = match call_once(svc, idx, path, body.clone(), fwd).await {
            Ok(buf) => match parse(buf) {
                Ok(v) => {
                    svc.backends[idx].record_items(items);
                    return Ok(v);
                }
                Err(e) => {
                    let err = CallError::Invalid(e);
                    svc.backends[idx].record_failure(&svc.tuning, &err.reason());
                    fwd.log.amend(&svc.backends[idx], err.reason());
                    err
                }
            },
            Err(e) => e,
        };
        if !err.is_backend_failure() {
            return Err(err);
        }
        let retry = if tried.len() <= svc.tuning.max_retries as usize { svc.pick_for(1, &tried, chars).first().copied() } else { None };
        match retry.or_else(|| svc.fallback_for(chars).filter(|f| use_fallback && !tried.contains(f))) {
            Some(next) => {
                let msg = if svc.backends[next].fallback { "falling back" } else { "retrying on another backend" };
                tracing::warn!(service = %svc.name, backend = %svc.backends[idx].url, retry_to = %svc.backends[next].url,
                    reason = %err.reason(), "{msg}");
                idx = next;
                tried.push(idx);
            }
            None => return Err(err),
        }
    }
}

/// 透明轉發並以串流回傳 body；只在連線建立失敗時改送其他後端（decision 不保證冪等），
/// 一般後端都連不上（或都不可用）時改送 fallback。輸入超過 `max_input_chars` 的後端不會被挑到。
pub async fn forward_streaming(svc: &ServicePool, path: &str, body: Bytes, fwd: &Forward) -> Result<Response, GatewayError> {
    let chars = body_chars(svc, &body);
    let mut tried = Vec::new();
    let mut last_err: Option<CallError> = None;
    loop {
        let retry = if tried.len() <= svc.tuning.max_retries as usize { svc.pick_for(1, &tried, chars).first().copied() } else { None };
        let Some(idx) = retry.or_else(|| svc.fallback_for(chars).filter(|f| !tried.contains(f))) else {
            if let Some(e) = last_err {
                return Err(e.into());
            }
            // 有後端可用，只是都放不下這個 request
            let usable = !svc.eligible(&[]).is_empty() || svc.fallback().is_some();
            return Err(if usable && chars > 0 { GatewayError::InputTooLong(chars) } else { GatewayError::NoBackend });
        };
        tried.push(idx);
        let backend = &svc.backends[idx];
        let guard = backend.start_call();
        let started = now_ms();
        match request(svc, idx, path, body.clone(), fwd).send().await {
            Ok(resp) => {
                let status = resp.status();
                fwd.log.record(backend, status.as_u16().to_string());
                if status.is_server_error() {
                    backend.record_failure(&svc.tuning, &format!("HTTP {}", status.as_u16()));
                } else {
                    backend.record_success();
                }
                let content_type = resp.headers().get(header::CONTENT_TYPE).cloned();
                let sse = content_type.as_ref().is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
                let mut scan = UsageScan::new(sse, status.is_success().then(|| fwd.log.clone()));
                // guard 隨串流結束才釋放，in-flight 數涵蓋整個回應傳輸
                let stream = resp.bytes_stream().map(move |chunk| {
                    let _ = &guard;
                    if let Ok(bytes) = &chunk {
                        scan.feed(bytes);
                    }
                    chunk
                });
                let mut out = Response::new(Body::from_stream(stream));
                *out.status_mut() = status;
                if let Some(ct) = content_type {
                    out.headers_mut().insert(header::CONTENT_TYPE, ct);
                }
                return Ok(out);
            }
            Err(e) => {
                let err = classify(&e);
                match err {
                    CallError::Timeout => backend.record_timeout(&svc.tuning, started),
                    _ => backend.record_failure(&svc.tuning, &err.reason()),
                }
                fwd.log.record(backend, err.reason());
                if !matches!(err, CallError::Connect(_)) {
                    return Err(err.into());
                }
                tracing::warn!(service = %svc.name, backend = %backend.url, reason = %err.reason(), "connect failed, retrying");
                last_err = Some(err);
            }
        }
    }
}

/// 從 JSON 回應 body 取出 `usage`。
fn response_usage(body: &[u8]) -> Option<serde_json::Value> {
    #[derive(serde::Deserialize)]
    struct WithUsage {
        usage: Option<serde_json::Value>,
    }
    serde_json::from_slice::<WithUsage>(body).ok()?.usage.filter(|u| u.is_object())
}

/// 串流轉發時順便找出回應的 `usage`，串流結束（或被丟棄）時記到 `CallLog`。
/// JSON 回應累積整個 body（超過 `MAX_JSON` 就放棄）；SSE 逐行檢查 `data:`，取最後一個非 null 的 `usage`
/// （OpenAI 格式要 client 帶 `stream_options.include_usage` 後端才會回）。
struct UsageScan {
    log: Option<CallLog>,
    sse: bool,
    buf: Vec<u8>,
    overflow: bool,
    usage: Option<serde_json::Value>,
}

impl UsageScan {
    const MAX_JSON: usize = 1 << 20;
    /// SSE 單行上限，避免沒有換行的異常回應無限累積
    const MAX_LINE: usize = 1 << 20;

    fn new(sse: bool, log: Option<CallLog>) -> Self {
        UsageScan { log, sse, buf: Vec::new(), overflow: false, usage: None }
    }

    fn feed(&mut self, bytes: &[u8]) {
        if self.log.is_none() || self.overflow {
            return;
        }
        if !self.sse {
            if self.buf.len() + bytes.len() > Self::MAX_JSON {
                self.overflow = true;
                self.buf = Vec::new();
            } else {
                self.buf.extend_from_slice(bytes);
            }
            return;
        }
        self.buf.extend_from_slice(bytes);
        let mut start = 0;
        while let Some(pos) = self.buf[start..].iter().position(|&b| b == b'\n') {
            let line = &self.buf[start..start + pos];
            start += pos + 1;
            self.usage = Self::sse_line_usage(line).or(self.usage.take());
        }
        self.buf.drain(..start);
        if self.buf.len() > Self::MAX_LINE {
            self.buf.clear();
        }
    }

    fn sse_line_usage(line: &[u8]) -> Option<serde_json::Value> {
        let data = line.strip_prefix(b"data:")?;
        // 大部分 chunk 沒有 usage，先用字串比對省下 JSON 解析
        if !data.windows(7).any(|w| w == b"\"usage\"") {
            return None;
        }
        response_usage(data.trim_ascii())
    }
}

impl Drop for UsageScan {
    fn drop(&mut self) {
        let Some(log) = &self.log else { return };
        let usage = if self.sse {
            // 最後一行可能沒有換行
            Self::sse_line_usage(self.buf.trim_ascii_end()).or(self.usage.take())
        } else if !self.overflow {
            response_usage(&self.buf)
        } else {
            None
        };
        if let Some(u) = usage {
            log.add_usage(&u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_usage_from_json_body() {
        let log = CallLog::default();
        let mut scan = UsageScan::new(false, Some(log.clone()));
        scan.feed(br#"{"model":"m","answers":{},"usa"#);
        scan.feed(br#"ge":{"input_tokens":69,"output_tokens":0,"sequences":1}}"#);
        drop(scan);
        assert_eq!(log.summary().usage, Some(json!({"input_tokens": 69, "output_tokens": 0, "sequences": 1})));
    }

    #[test]
    fn scans_last_usage_from_sse() {
        let log = CallLog::default();
        let mut scan = UsageScan::new(true, Some(log.clone()));
        scan.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\ndata: {\"choices\":[],\"us");
        scan.feed(b"age\":{\"prompt_tokens\":22,\"completion_tokens\":3,\"total_tokens\":25}}\n\ndata: [DONE]\n\n");
        drop(scan);
        assert_eq!(log.summary().usage, Some(json!({"prompt_tokens": 22, "completion_tokens": 3, "total_tokens": 25})));
    }

    #[test]
    fn sse_without_usage_records_nothing() {
        let log = CallLog::default();
        let mut scan = UsageScan::new(true, Some(log.clone()));
        scan.feed(b"data: {\"choices\":[]}\n\ndata: [DONE]");
        drop(scan);
        assert_eq!(log.summary().usage, None);
    }

    #[test]
    fn sums_usage_across_calls() {
        let log = CallLog::default();
        log.add_usage(&json!({"prompt_tokens": 3, "total_tokens": 3, "prompt_tokens_details": null}));
        log.add_usage(&json!({"prompt_tokens": 4, "total_tokens": 4, "prompt_tokens_details": null}));
        log.add_usage(&json!(null));
        assert_eq!(log.summary().usage, Some(json!({"prompt_tokens": 7, "total_tokens": 7, "prompt_tokens_details": null})));
    }

    #[test]
    fn counts_chars_of_string_values_only() {
        let v = json!({"state": "一二三", "questions": {"q": {"type": "noul", "instructions": "ab"}}, "n": 12, "ok": true});
        assert_eq!(text_chars(&v), 3 + 4 + 2);
        assert_eq!(text_chars(&json!({"messages": [{"role": "user", "content": "hi"}]})), 4 + 2);
    }
}
