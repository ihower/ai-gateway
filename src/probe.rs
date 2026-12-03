//! 啟動 / reload 時的後端探測與建立後端池（SPEC §7.1、§8.2）。

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::backend::{Backend, Pool, ServicePool, unix_now};
use crate::config::{Config, ServiceKind};
use crate::upstream::classify;

fn probe_request(kind: ServiceKind, model: Option<&str>) -> (&'static str, Value, &'static str) {
    let (path, mut body, key) = match kind {
        ServiceKind::Embedding => ("/v1/embeddings", json!({"input": "ping"}), "data"),
        ServiceKind::Reranker => ("/v2/rerank", json!({"query": "ping", "documents": ["ping"]}), "results"),
        ServiceKind::Decision => (
            "/v1/systemone",
            json!({"state": "ping", "questions": {"probe": {"type": "noul", "instructions": "Is this a test?"}}}),
            "answers",
        ),
        // max_tokens 1：只確認模型能生成，不浪費時間
        ServiceKind::Chat => (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}),
            "choices",
        ),
    };
    if let Some(m) = model {
        body["model"] = Value::from(m);
    }
    (path, body, key)
}

/// 對後端實際打一次該服務的 API；回 2xx 且回應含預期欄位才算通過。
pub async fn probe_backend(client: &reqwest::Client, kind: ServiceKind, url: &str, model: Option<&str>) -> Result<(), String> {
    let (path, body, key) = probe_request(kind, model);
    let resp = client.post(format!("{url}{path}")).json(&body).send().await.map_err(|e| reason(&e))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("HTTP {}", status.as_u16()));
    }
    let value: Value = resp.json().await.map_err(|e| {
        if e.is_timeout() { "timeout".to_string() } else { "invalid response: not JSON".to_string() }
    })?;
    if value.get(key).is_none() {
        return Err(format!("invalid response: missing \"{key}\""));
    }
    Ok(())
}

fn reason(e: &reqwest::Error) -> String {
    match classify(e) {
        crate::upstream::CallError::Timeout => "timeout".to_string(),
        crate::upstream::CallError::Connect(m) | crate::upstream::CallError::Other(m) => m,
        other => format!("{other:?}"),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Changes {
    pub added: Vec<String>,
    pub removed: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisabledBackend {
    pub service: String,
    pub url: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReport {
    pub version: u64,
    pub config_path: String,
    pub changes: BTreeMap<String, Changes>,
    pub disabled: Vec<DisabledBackend>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// 並行探測所有後端並建立新的後端池；連不上的後端標記為停用。
/// `prev` 為目前生效的池：用來計算差異，並讓 URL 相同的後端沿用統計數字。
pub async fn build_pool(config: Config, version: u64, prev: Option<&Pool>) -> (Pool, LoadReport) {
    let probe_client = reqwest::Client::builder()
        .timeout(Duration::from_millis(config.probe.timeout_ms))
        .build()
        .expect("reqwest client");
    let prev_stats = prev.map(|p| p.stats_by_url()).unwrap_or_default();

    let services = config.services();
    let probes = services.iter().flat_map(|(name, kind, svc)| {
        let client = &probe_client;
        svc.urls().map(move |url| async move {
            let result = probe_backend(client, *kind, url, svc.probe_model.as_deref()).await;
            (name.as_str(), url.to_string(), result.err())
        })
    });
    let results = futures::future::join_all(probes).await;

    let mut disabled = Vec::new();
    let mut changes = BTreeMap::new();
    let mut pools = Vec::new();
    for (name, kind, svc) in &services {
        let mut make = |url: &str, weight: u32| {
            let failure = results.iter().find(|(n, u, _)| n == name && u == url).and_then(|(_, _, e)| e.clone());
            if let Some(reason) = &failure {
                tracing::warn!(service = %name, backend = %url, reason, "backend disabled: probe failed");
                disabled.push(DisabledBackend { service: name.clone(), url: url.to_string(), reason: reason.clone() });
            }
            let stats = prev_stats.get(&(name.clone(), url.to_string())).cloned().unwrap_or_default();
            Backend::new(name, url.to_string(), weight, failure, stats)
        };
        let mut backends: Vec<Arc<Backend>> = svc.backends.iter().map(|b| Arc::new(make(&b.url, b.weight).with_name(b.name.as_deref()).with_max_input_chars(b.max_input_chars))).collect();
        if let Some(f) = &svc.fallback {
            backends.push(Arc::new(make(&f.url, 1).with_name(f.name.as_deref()).with_max_input_chars(f.max_input_chars).into_fallback(f.request_timeout_ms)));
        }
        if backends.iter().all(|b| b.is_disabled()) {
            tracing::error!(service = %name, "all backends disabled; requests will get 503");
        }
        pools.push(ServicePool::new(*kind, name, svc, backends));
    }
    // 新舊設定的所有後端池（含 reload 時被移除的 chat 群組）
    let mut names: Vec<String> = pools.iter().map(|p| p.name.clone()).collect();
    if let Some(p) = prev {
        let removed: Vec<String> = p.services().map(|s| s.name.clone()).filter(|n| !names.contains(n)).collect();
        names.extend(removed);
    }
    for name in names {
        let urls = |s: Option<&ServicePool>| -> Vec<String> { s.map(|s| s.backends.iter().map(|b| b.url.clone()).collect()).unwrap_or_default() };
        let old = urls(prev.and_then(|p| p.service(&name)));
        let new = urls(pools.iter().find(|p| p.name == name));
        changes.insert(
            name,
            Changes {
                added: if prev.is_some() { new.iter().filter(|u| !old.contains(u)).cloned().collect() } else { new.clone() },
                removed: old.iter().filter(|u| !new.contains(u)).cloned().collect(),
            },
        );
    }
    drop(services);

    let report = LoadReport { version, config_path: config.path.display().to_string(), changes, disabled, warnings: Vec::new() };
    let mut pools = pools.into_iter();
    let embedding = pools.next().unwrap();
    let reranker = pools.next().unwrap();
    let decision = pools.next().unwrap();
    let chat = pools.map(|p| (p.name.trim_start_matches("chat/").to_string(), p)).collect();
    let pool = Pool { version, loaded_at_unix: unix_now(), config: Arc::new(config), embedding, reranker, decision, chat };
    (pool, report)
}
