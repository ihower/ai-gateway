//! 設定檔 `config.yaml` 的載入與驗證（SPEC §2）。

use std::collections::BTreeMap;
use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceKind {
    Embedding,
    Reranker,
    Decision,
    /// OpenAI chat completions；選填，可分成多個群組（`services.chat.groups`），各組有自己的後端池。
    Chat,
}

impl ServiceKind {
    pub const ALL: [ServiceKind; 4] = [ServiceKind::Embedding, ServiceKind::Reranker, ServiceKind::Decision, ServiceKind::Chat];

    pub fn as_str(self) -> &'static str {
        match self {
            ServiceKind::Embedding => "embedding",
            ServiceKind::Reranker => "reranker",
            ServiceKind::Decision => "decision",
            ServiceKind::Chat => "chat",
        }
    }

    /// 是否有「處理筆數」（`items`）的概念；decision 與 chat 整包轉發，沒有。
    pub fn counts_items(self) -> bool {
        matches!(self, ServiceKind::Embedding | ServiceKind::Reranker)
    }
}

impl fmt::Display for ServiceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub path: PathBuf,
    pub server: ServerConfig,
    pub probe: ProbeConfig,
    pub embedding: ServiceConfig,
    pub reranker: ServiceConfig,
    pub decision: ServiceConfig,
    /// 選填；未設定時沒有任何群組。
    pub chat: ChatConfig,
    /// 以 decision 後端提供 rerank（SPEC §6.4）；`None` 表示未啟用。
    pub decision_reranker: Option<DecisionRerankerConfig>,
}

impl Config {
    /// 所有後端池的設定：(名稱, 種類, 設定)。名稱為 `embedding`、`reranker`、`decision`，
    /// chat 每個群組一個，名稱為 `chat/<group>`（見 `chat_service_name`）。
    pub fn services(&self) -> Vec<(String, ServiceKind, &ServiceConfig)> {
        let fixed = [
            (ServiceKind::Embedding, &self.embedding),
            (ServiceKind::Reranker, &self.reranker),
            (ServiceKind::Decision, &self.decision),
        ];
        let chat = self.chat.groups.iter().map(|(g, c)| (chat_service_name(g), ServiceKind::Chat, c));
        fixed.into_iter().map(|(k, c)| (k.as_str().to_string(), k, c)).chain(chat).collect()
    }
}

/// chat 群組的後端池名稱（status、log、`/healthcheck`、metrics 共用）。
pub fn chat_service_name(group: &str) -> String {
    format!("chat/{group}")
}

/// `services.chat`：依 request 的 `model` 欄位分組，`POST /v1/chat/completions` 送到該 model 所屬群組的後端。
#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatConfig {
    pub groups: BTreeMap<String, ServiceConfig>,
}

impl ChatConfig {
    /// `model` 所屬的群組名稱。
    pub fn group_of(&self, model: &str) -> Option<&str> {
        self.groups.iter().find(|(_, g)| g.models.iter().any(|m| m == model)).map(|(name, _)| name.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub listen: SocketAddr,
    #[serde(default)]
    pub admin_listen: Option<SocketAddr>,
    pub control_socket: PathBuf,
    #[serde(default = "default_shutdown_timeout")]
    pub shutdown_timeout_secs: u64,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeConfig {
    #[serde(default = "default_probe_timeout")]
    pub timeout_ms: u64,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        ProbeConfig { timeout_ms: default_probe_timeout() }
    }
}

/// 每個 service 生效的調校參數（`defaults` 套上 service 層級的覆寫後的結果）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tuning {
    pub connect_timeout_ms: u64,
    pub request_timeout_ms: u64,
    pub max_retries: u32,
    pub unhealthy_threshold: u32,
    pub unhealthy_cooldown_secs: u64,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            connect_timeout_ms: 1000,
            request_timeout_ms: 30000,
            max_retries: 1,
            unhealthy_threshold: 3,
            unhealthy_cooldown_secs: 600,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ServiceConfig {
    pub tuning: Tuning,
    /// 探測請求帶的 `model`；chat 群組固定為 `models` 的第一個。
    pub probe_model: Option<String>,
    /// chat 群組接受的 model 名稱；其他 service 為空。
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    pub backends: Vec<BackendConfig>,
    /// 所有 `backends` 都失效時才使用的後端（SPEC §8.6）。
    pub fallback: Option<FallbackConfig>,
    /// 長文件切段（SPEC §5.4）；只有 reranker 可設定。
    pub chunking: Option<ChunkingConfig>,
}

impl ServiceConfig {
    /// 所有後端 URL，fallback 排在最後。
    pub fn urls(&self) -> impl Iterator<Item = &str> {
        self.backends.iter().map(|b| b.url.as_str()).chain(self.fallback.iter().map(|f| f.url.as_str()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendConfig {
    pub url: String,
    /// 顯示用名稱（status、`/admin/backends`）；未填則用 url。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default = "default_weight")]
    pub weight: u32,
    /// 可接受的輸入字元數上限（request 中所有 JSON 字串值的字元數總和）；超過時不挑這個後端。
    /// `None` = 不限制。只有 decision 與 chat 可設定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_chars: Option<usize>,
}

impl BackendConfig {
    pub fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.url)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FallbackConfig {
    pub url: String,
    /// 顯示用名稱；未填則用 url。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 覆寫 service 的 `request_timeout_ms`；CPU 推論較慢，通常要設得較長。
    #[serde(default)]
    pub request_timeout_ms: Option<u64>,
    /// 同 `BackendConfig::max_input_chars`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_chars: Option<usize>,
}

/// rerank 的長文件切段：超過 `max_chars` 個字元的 document 切成多段分別算分，取最高分。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChunkingConfig {
    pub max_chars: usize,
    #[serde(default)]
    pub overlap_chars: usize,
}

impl ChunkingConfig {
    fn validate(&self, section: &str) -> anyhow::Result<()> {
        if self.max_chars == 0 || self.overlap_chars >= self.max_chars {
            bail!("{section}.chunking: max_chars must be at least 1 and overlap_chars must be less than max_chars");
        }
        Ok(())
    }
}

/// `POST /decision/v2/rerank` 的設定：沒有自己的後端，共用 `services.decision` 的後端池。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRerankerConfig {
    /// 每個 (query, document) 配對的 state；`{query}`、`{document}` 會被替換。
    #[serde(default = "default_state_template")]
    pub state_template: String,
    /// 是非題的題目，「是」的機率即相關度；client 可用非標準欄位 `instructions` 覆寫。
    #[serde(default = "default_relevance_instructions")]
    pub instructions: String,
    /// 送給 decision 後端的 `model` 欄位；`None` = 不帶。
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_max_documents")]
    pub max_documents: usize,
    /// 單一 rerank request 同時送出的 decision 呼叫上限；`None` = 不限制。
    #[serde(default)]
    pub max_concurrency: Option<usize>,
    /// 放進 state 前把 document 截斷到這個字元數；`None` = 不截斷。與 `chunking` 擇一。
    #[serde(default)]
    pub max_document_chars: Option<usize>,
    /// 一般後端失敗時，是否把整個 request 改送 `services.decision.fallback`。
    #[serde(default = "default_true")]
    pub use_fallback: bool,
    /// 長文件切段；`None` = 不切。與 `max_document_chars` 擇一。
    #[serde(default)]
    pub chunking: Option<ChunkingConfig>,
}

impl DecisionRerankerConfig {
    fn validate(&self) -> anyhow::Result<()> {
        if !self.state_template.contains("{document}") {
            bail!("services.decision_reranker.state_template must contain {{document}}");
        }
        if self.instructions.trim().is_empty() {
            bail!("services.decision_reranker.instructions must not be empty");
        }
        if self.max_documents == 0 || self.max_concurrency == Some(0) || self.max_document_chars == Some(0) {
            bail!("services.decision_reranker: max_documents / max_concurrency / max_document_chars must be at least 1");
        }
        if self.max_document_chars.is_some() && self.chunking.is_some() {
            bail!("services.decision_reranker: max_document_chars and chunking are mutually exclusive");
        }
        if let Some(c) = &self.chunking {
            c.validate("services.decision_reranker")?;
        }
        Ok(())
    }
}

fn default_state_template() -> String {
    "Query: {query}\n\nDocument: {document}".to_string()
}
fn default_relevance_instructions() -> String {
    "Does the document contain information that helps answer the query?".to_string()
}
fn default_max_documents() -> usize {
    1000
}
fn default_true() -> bool {
    true
}

fn default_shutdown_timeout() -> u64 {
    60
}
fn default_max_body_bytes() -> usize {
    32 * 1024 * 1024
}
fn default_probe_timeout() -> u64 {
    10000
}
fn default_weight() -> u32 {
    1
}

// ---- 檔案格式 ----

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    server: ServerConfig,
    #[serde(default)]
    defaults: RawTuning,
    #[serde(default)]
    probe: ProbeConfig,
    services: RawServices,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawServices {
    embedding: RawService,
    reranker: RawService,
    decision: RawService,
    #[serde(default)]
    chat: Option<RawChat>,
    #[serde(default)]
    decision_reranker: Option<DecisionRerankerConfig>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct RawTuning {
    connect_timeout_ms: Option<u64>,
    request_timeout_ms: Option<u64>,
    max_retries: Option<u32>,
    unhealthy_threshold: Option<u32>,
    unhealthy_cooldown_secs: Option<u64>,
}

impl RawTuning {
    fn apply(&self, base: &Tuning) -> Tuning {
        Tuning {
            connect_timeout_ms: self.connect_timeout_ms.unwrap_or(base.connect_timeout_ms),
            request_timeout_ms: self.request_timeout_ms.unwrap_or(base.request_timeout_ms),
            max_retries: self.max_retries.unwrap_or(base.max_retries),
            unhealthy_threshold: self.unhealthy_threshold.unwrap_or(base.unhealthy_threshold),
            unhealthy_cooldown_secs: self.unhealthy_cooldown_secs.unwrap_or(base.unhealthy_cooldown_secs),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawChat {
    groups: BTreeMap<String, RawService>,
    // 各群組的預設值，群組內可再覆寫
    connect_timeout_ms: Option<u64>,
    request_timeout_ms: Option<u64>,
    max_retries: Option<u32>,
    unhealthy_threshold: Option<u32>,
    unhealthy_cooldown_secs: Option<u64>,
}

impl RawChat {
    fn into_config(self, defaults: &Tuning) -> anyhow::Result<ChatConfig> {
        let overrides = RawTuning {
            connect_timeout_ms: self.connect_timeout_ms,
            request_timeout_ms: self.request_timeout_ms,
            max_retries: self.max_retries,
            unhealthy_threshold: self.unhealthy_threshold,
            unhealthy_cooldown_secs: self.unhealthy_cooldown_secs,
        };
        let chat_defaults = overrides.apply(defaults);
        if self.groups.is_empty() {
            bail!("services.chat.groups must contain at least one group");
        }
        let mut groups = BTreeMap::new();
        for (name, raw) in self.groups {
            let valid = !name.is_empty()
                && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
            if !valid {
                bail!("services.chat.groups: invalid group name {name:?} (use a-z, 0-9, '-' and '_')");
            }
            let section = format!("chat.groups.{name}");
            if raw.probe_model.is_some() {
                bail!("services.{section}: probe_model is not supported for chat groups (the first of models is used)");
            }
            if raw.models.is_empty() {
                bail!("services.{section}.models must contain at least one model");
            }
            let mut cfg = raw.into_config(ServiceKind::Chat, &section, &chat_defaults)?;
            for m in &cfg.models {
                if m.trim().is_empty() || m.trim() != m {
                    bail!("services.{section}.models: invalid model name {m:?}");
                }
                if let Some((other, _)) = groups.iter().find(|(_, g): &(&String, &ServiceConfig)| g.models.contains(m)) {
                    bail!("services.chat.groups: model {m:?} is listed in both {other} and {name}");
                }
                if cfg.models.iter().filter(|x| *x == m).count() > 1 {
                    bail!("services.{section}.models: duplicate model {m:?}");
                }
            }
            // model 原樣轉送，後端必須認得這個名稱，所以探測就用它
            cfg.probe_model = cfg.models.first().cloned();
            groups.insert(name, cfg);
        }
        Ok(ChatConfig { groups })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawService {
    #[serde(default)]
    probe_model: Option<String>,
    /// 只有 chat 群組可設定。
    #[serde(default)]
    models: Vec<String>,
    backends: Vec<BackendConfig>,
    #[serde(default)]
    fallback: Option<FallbackConfig>,
    #[serde(default)]
    chunking: Option<ChunkingConfig>,
    // service 層級可覆寫 defaults 的任一欄位
    connect_timeout_ms: Option<u64>,
    request_timeout_ms: Option<u64>,
    max_retries: Option<u32>,
    unhealthy_threshold: Option<u32>,
    unhealthy_cooldown_secs: Option<u64>,
}

impl RawService {
    /// `section` 為錯誤訊息中 `services.` 之後的路徑，例如 `embedding`、`chat.groups.ocr`。
    fn into_config(self, kind: ServiceKind, section: &str, defaults: &Tuning) -> anyhow::Result<ServiceConfig> {
        let overrides = RawTuning {
            connect_timeout_ms: self.connect_timeout_ms,
            request_timeout_ms: self.request_timeout_ms,
            max_retries: self.max_retries,
            unhealthy_threshold: self.unhealthy_threshold,
            unhealthy_cooldown_secs: self.unhealthy_cooldown_secs,
        };
        let tuning = overrides.apply(defaults);
        if tuning.unhealthy_threshold == 0 {
            bail!("services.{section}.unhealthy_threshold must be at least 1");
        }
        if self.backends.is_empty() {
            bail!("services.{section}.backends must contain at least one backend");
        }
        let mut backends = Vec::with_capacity(self.backends.len());
        for b in self.backends {
            let url = normalize_url(&b.url).with_context(|| format!("services.{section}.backends: invalid url {:?}", b.url))?;
            if b.weight == 0 {
                bail!("services.{section}.backends: weight of {url} must be at least 1");
            }
            if backends.iter().any(|x: &BackendConfig| x.url == url) {
                bail!("services.{section}.backends: duplicate url {url}");
            }
            let name = check_name(section, b.name, &url, &backends)?;
            check_max_input_chars(kind, section, &url, b.max_input_chars)?;
            backends.push(BackendConfig { url, name, weight: b.weight, max_input_chars: b.max_input_chars });
        }
        let fallback = match self.fallback {
            Some(f) => {
                let url = normalize_url(&f.url).with_context(|| format!("services.{section}.fallback: invalid url {:?}", f.url))?;
                if backends.iter().any(|b| b.url == url) {
                    bail!("services.{section}.fallback: {url} is also listed in backends");
                }
                let name = check_name(section, f.name, &url, &backends)?;
                check_max_input_chars(kind, section, &url, f.max_input_chars)?;
                Some(FallbackConfig { url, name, request_timeout_ms: f.request_timeout_ms, max_input_chars: f.max_input_chars })
            }
            None => None,
        };
        if !self.models.is_empty() && kind != ServiceKind::Chat {
            bail!("services.{section}.models is only supported for chat groups");
        }
        if let Some(c) = &self.chunking {
            if kind != ServiceKind::Reranker {
                bail!("services.{section}.chunking is only supported for reranker");
            }
            c.validate(&format!("services.{section}"))?;
        }
        Ok(ServiceConfig { tuning, probe_model: self.probe_model, models: self.models, backends, fallback, chunking: self.chunking })
    }
}

/// `max_input_chars` 只對整包轉發的 decision / chat 有意義；embedding / reranker 由 gateway 拆分，另有 chunking。
fn check_max_input_chars(kind: ServiceKind, section: &str, url: &str, limit: Option<usize>) -> anyhow::Result<()> {
    match limit {
        None => Ok(()),
        Some(_) if !matches!(kind, ServiceKind::Decision | ServiceKind::Chat) => {
            bail!("services.{section}: max_input_chars is only supported for decision and chat")
        }
        Some(0) => bail!("services.{section}: max_input_chars of {url} must be at least 1"),
        Some(_) => Ok(()),
    }
}

/// 驗證選填的 `name`：去除前後空白、不可為空字串，同一 service 內不可與其他後端的顯示名稱重複。
fn check_name(section: &str, name: Option<String>, url: &str, others: &[BackendConfig]) -> anyhow::Result<Option<String>> {
    let name = match name {
        Some(n) if n.trim().is_empty() => bail!("services.{section}: name of {url} must not be empty"),
        Some(n) => Some(n.trim().to_string()),
        None => None,
    };
    let display = name.as_deref().unwrap_or(url);
    if others.iter().any(|b| b.display_name() == display) {
        bail!("services.{section}: duplicate backend name {display:?}");
    }
    Ok(name)
}

fn normalize_url(raw: &str) -> anyhow::Result<String> {
    let parsed = url::Url::parse(raw.trim())?;
    // 沒有編入 TLS，只支援 http 後端
    if parsed.scheme() != "http" {
        bail!("only http:// backends are supported");
    }
    if parsed.host_str().is_none() {
        bail!("missing host");
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

/// 相對路徑以設定檔所在目錄為基準。
fn resolve_relative(base_dir: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() { p.to_path_buf() } else { base_dir.join(p) }
}

pub fn load(path: &Path) -> anyhow::Result<Config> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    parse(&text, path)
}

pub fn parse(text: &str, path: &Path) -> anyhow::Result<Config> {
    let raw: RawConfig = serde_yaml::from_str(text).with_context(|| format!("invalid config {}", path.display()))?;
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let defaults = raw.defaults.apply(&Tuning::default());
    if let Some(dr) = &raw.services.decision_reranker {
        dr.validate()?;
    }
    let mut server = raw.server;
    server.control_socket = resolve_relative(&base_dir, &server.control_socket);
    Ok(Config {
        server,
        probe: raw.probe,
        embedding: raw.services.embedding.into_config(ServiceKind::Embedding, "embedding", &defaults)?,
        reranker: raw.services.reranker.into_config(ServiceKind::Reranker, "reranker", &defaults)?,
        decision: raw.services.decision.into_config(ServiceKind::Decision, "decision", &defaults)?,
        chat: match raw.services.chat {
            Some(c) => c.into_config(&defaults)?,
            None => ChatConfig::default(),
        },
        decision_reranker: raw.services.decision_reranker,
        path,
    })
}

/// 只讀出 `server.control_socket`，供 `reload` / `status` 找到執行中的 gateway。
/// 刻意不做完整驗證：設定檔有錯時仍要能送出 reload，讓 gateway 回報錯誤。
pub fn read_control_socket(path: &Path) -> anyhow::Result<PathBuf> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    let value: serde_yaml::Value = serde_yaml::from_str(&text).with_context(|| format!("invalid YAML {}", path.display()))?;
    let socket = value
        .get("server")
        .and_then(|s| s.get("control_socket"))
        .and_then(|s| s.as_str())
        .with_context(|| format!("server.control_socket not found in {}", path.display()))?;
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok(resolve_relative(&base_dir, Path::new(socket)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
server:
  listen: "127.0.0.1:8080"
  control_socket: "run/control.sock"
defaults:
  max_retries: 2
services:
  embedding:
    backends:
      - url: "http://10.0.0.1:1/"
      - url: "http://10.0.0.2:1"
        weight: 3
  reranker:
    request_timeout_ms: 5000
    backends: [{url: "http://10.0.0.3:1"}]
  decision:
    probe_model: clef-flash
    backends: [{url: "http://10.0.0.4:1"}]
"#;

    #[test]
    fn parses_and_applies_overrides() {
        let c = parse(SAMPLE, Path::new("/etc/gw/config.yaml")).unwrap();
        assert_eq!(c.server.control_socket, PathBuf::from("/etc/gw/run/control.sock"));
        assert_eq!(c.embedding.backends[0].url, "http://10.0.0.1:1");
        assert_eq!(c.embedding.backends[1].weight, 3);
        assert_eq!(c.embedding.tuning.max_retries, 2);
        assert_eq!(c.reranker.tuning.request_timeout_ms, 5000);
        assert_eq!(c.reranker.tuning.max_retries, 2);
        assert_eq!(c.embedding.tuning.unhealthy_threshold, 3);
        assert_eq!(c.embedding.tuning.unhealthy_cooldown_secs, 600);
        assert_eq!(c.decision.probe_model.as_deref(), Some("clef-flash"));
        assert!(c.embedding.fallback.is_none());

        let with_fallback = SAMPLE.replace(
            "        weight: 3\n",
            "        weight: 3\n    fallback:\n      url: \"http://127.0.0.1:9/\"\n      request_timeout_ms: 120000\n",
        );
        let c = parse(&with_fallback, Path::new("c.yaml")).unwrap();
        let f = c.embedding.fallback.unwrap();
        assert_eq!((f.url.as_str(), f.request_timeout_ms), ("http://127.0.0.1:9", Some(120000)));
    }

    #[test]
    fn parses_decision_reranker() {
        assert!(parse(SAMPLE, Path::new("c.yaml")).unwrap().decision_reranker.is_none());
        let c = parse(&format!("{SAMPLE}  decision_reranker: {{}}\n"), Path::new("c.yaml")).unwrap();
        let dr = c.decision_reranker.unwrap();
        assert_eq!(dr.state_template, "Query: {query}\n\nDocument: {document}");
        assert_eq!((dr.max_documents, dr.max_concurrency, dr.use_fallback), (1000, None, true));
        let c = parse(&format!("{SAMPLE}  decision_reranker:\n    max_concurrency: 4\n    use_fallback: false\n"), Path::new("c.yaml"))
            .unwrap();
        let dr = c.decision_reranker.unwrap();
        assert_eq!((dr.max_concurrency, dr.use_fallback), (Some(4), false));
        let c = parse(&format!("{SAMPLE}  decision_reranker:\n    chunking: {{max_chars: 10, overlap_chars: 2}}\n"), Path::new("c.yaml"))
            .unwrap();
        assert_eq!(c.decision_reranker.unwrap().chunking, Some(ChunkingConfig { max_chars: 10, overlap_chars: 2 }));
        for bad in [
            "state_template: \"{query}\"",
            "max_concurrency: 0",
            "instructions: \" \"",
            "unknown: 1",
            "chunking: {max_chars: 10, overlap_chars: 10}",
            "chunking: {max_chars: 10}\n    max_document_chars: 100",
        ] {
            assert!(parse(&format!("{SAMPLE}  decision_reranker:\n    {bad}\n"), Path::new("c.yaml")).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_bad_configs() {
        let dup = SAMPLE.replace("http://10.0.0.2:1", "http://10.0.0.1:1");
        assert!(parse(&dup, Path::new("c.yaml")).unwrap_err().to_string().contains("duplicate"));
        let empty = SAMPLE.replace(r#"backends: [{url: "http://10.0.0.3:1"}]"#, "backends: []");
        assert!(parse(&empty, Path::new("c.yaml")).unwrap_err().to_string().contains("at least one"));
        let bad_url = SAMPLE.replace("http://10.0.0.3:1", "ftp://x");
        assert!(parse(&bad_url, Path::new("c.yaml")).is_err());
        let https = SAMPLE.replace("http://10.0.0.3:1", "https://10.0.0.3:1");
        assert!(format!("{:#}", parse(&https, Path::new("c.yaml")).unwrap_err()).contains("only http://"));
        let unknown = SAMPLE.replace("max_retries: 2", "max_retry: 2");
        assert!(parse(&unknown, Path::new("c.yaml")).is_err());
        let dup_fallback = SAMPLE.replace("        weight: 3\n", "        weight: 3\n    fallback: {url: \"http://10.0.0.1:1\"}\n");
        assert!(parse(&dup_fallback, Path::new("c.yaml")).unwrap_err().to_string().contains("also listed"));
        let rerank_fallback = SAMPLE.replace("    request_timeout_ms: 5000\n", "    request_timeout_ms: 5000\n    fallback: {url: \"http://10.0.0.9:1\"}\n");
        assert_eq!(parse(&rerank_fallback, Path::new("c.yaml")).unwrap().reranker.fallback.unwrap().url, "http://10.0.0.9:1");
    }

    #[test]
    fn parses_max_input_chars() {
        let dec = r#"backends: [{url: "http://10.0.0.4:1"}]"#;
        let with = |b: &str| SAMPLE.replace(dec, b);
        let c = parse(&with(r#"backends: [{url: "http://10.0.0.4:1", max_input_chars: 7000}]
    fallback: {url: "http://10.0.0.5:1", max_input_chars: 100}"#), Path::new("c.yaml")).unwrap();
        assert_eq!(c.decision.backends[0].max_input_chars, Some(7000));
        assert_eq!(c.decision.fallback.unwrap().max_input_chars, Some(100));
        assert_eq!(parse(SAMPLE, Path::new("c.yaml")).unwrap().decision.backends[0].max_input_chars, None);
        let zero = with(r#"backends: [{url: "http://10.0.0.4:1", max_input_chars: 0}]"#);
        assert!(parse(&zero, Path::new("c.yaml")).unwrap_err().to_string().contains("at least 1"));
        let rr = SAMPLE.replace(r#"[{url: "http://10.0.0.3:1"}]"#, r#"[{url: "http://10.0.0.3:1", max_input_chars: 10}]"#);
        assert!(parse(&rr, Path::new("c.yaml")).unwrap_err().to_string().contains("only supported for decision and chat"));
    }

    #[test]
    fn chat_is_optional_and_grouped_by_model() {
        let c = parse(SAMPLE, Path::new("c.yaml")).unwrap();
        assert!(c.chat.groups.is_empty());
        assert_eq!(c.services().len(), 3);
        let chat = |body: &str| format!("{SAMPLE}  chat:\n{body}");
        let ocr = "      ocr:\n        models: [ocr-1, ocr-1-alias]\n        backends: [{url: \"http://10.0.0.5:1/\"}]\n";
        let two = chat(&format!(
            "    request_timeout_ms: 600000\n    groups:\n{ocr}      plamo:\n        models: [plamo]\n        max_retries: 0\n        backends: [{{url: \"http://10.0.0.5:1\"}}]\n"
        ));
        let c = parse(&two, Path::new("c.yaml")).unwrap();
        let g = &c.chat.groups["ocr"];
        assert_eq!(g.backends[0].url, "http://10.0.0.5:1");
        assert_eq!(g.probe_model.as_deref(), Some("ocr-1"), "probe uses the first model");
        // chat 層級覆寫 defaults，群組層級再覆寫 chat 層級；同一 URL 可出現在不同群組
        assert_eq!((g.tuning.request_timeout_ms, g.tuning.max_retries), (600000, 2));
        assert_eq!((c.chat.groups["plamo"].tuning.request_timeout_ms, c.chat.groups["plamo"].tuning.max_retries), (600000, 0));
        assert_eq!((c.chat.group_of("ocr-1-alias"), c.chat.group_of("plamo"), c.chat.group_of("x")), (Some("ocr"), Some("plamo"), None));
        let names: Vec<String> = c.services().into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(names, ["embedding", "reranker", "decision", "chat/ocr", "chat/plamo"]);

        let one = |name: &str, extra: &str| format!("    groups:\n      {name}:\n{extra}        backends: [{{url: \"http://10.0.0.5:1\"}}]\n");
        for (bad, msg) in [
            ("    groups: {}\n".to_string(), "at least one group"),
            ("    groups:\n      ocr:\n        models: [a]\n        backends: []\n".to_string(), "services.chat.groups.ocr.backends"),
            (one("OCR", "        models: [a]\n"), "invalid group name"),
            (one("ocr", ""), "models must contain at least one model"),
            (one("ocr", "        models: [a, a]\n"), "duplicate model"),
            (one("ocr", "        models: [\" a\"]\n"), "invalid model name"),
            (one("ocr", "        models: [a]\n        probe_model: a\n"), "probe_model is not supported"),
            (format!("{}      b:\n        models: [a]\n        backends: [{{url: \"http://10.0.0.6:1\"}}]\n", one("ocr", "        models: [a]\n")), "listed in both"),
            ("    backends: [{url: \"http://10.0.0.5:1\"}]\n".to_string(), "unknown field"),
        ] {
            let err = format!("{:#}", parse(&chat(&bad), Path::new("c.yaml")).unwrap_err());
            assert!(err.contains(msg), "{bad}: {err}");
        }
        let err = format!("{:#}", parse(&SAMPLE.replace("    probe_model: clef-flash\n", "    models: [x]\n"), Path::new("c.yaml")).unwrap_err());
        assert!(err.contains("only supported for chat groups"), "{err}");
    }

    #[test]
    fn parses_reranker_chunking() {
        assert!(parse(SAMPLE, Path::new("c.yaml")).unwrap().reranker.chunking.is_none());
        let with = |service: &str, chunking: &str| {
            let anchor = format!("  {service}:\n");
            SAMPLE.replace(&anchor, &format!("{anchor}    chunking: {chunking}\n"))
        };
        let c = parse(&with("reranker", "{max_chars: 2000}"), Path::new("c.yaml")).unwrap();
        assert_eq!(c.reranker.chunking, Some(ChunkingConfig { max_chars: 2000, overlap_chars: 0 }));
        assert!(parse(&with("reranker", "{max_chars: 0}"), Path::new("c.yaml")).is_err());
        assert!(parse(&with("reranker", "{max_chars: 5, overlap_chars: 6}"), Path::new("c.yaml")).is_err());
        let err = parse(&with("embedding", "{max_chars: 5}"), Path::new("c.yaml")).unwrap_err();
        assert!(err.to_string().contains("only supported for reranker"), "{err}");
    }

    #[test]
    fn backend_name_is_optional_trimmed_and_unique() {
        let named = SAMPLE.replace(
            "      - url: \"http://10.0.0.1:1/\"\n",
            "      - url: \"http://10.0.0.1:1/\"\n        name: \" gpu-1 \"\n",
        );
        let c = parse(&named, Path::new("c.yaml")).unwrap();
        assert_eq!(c.embedding.backends[0].name.as_deref(), Some("gpu-1"));
        assert_eq!(c.embedding.backends[1].name, None);
        assert_eq!(c.embedding.backends[1].display_name(), "http://10.0.0.2:1");

        let empty = SAMPLE.replace("      - url: \"http://10.0.0.1:1/\"\n", "      - url: \"http://10.0.0.1:1/\"\n        name: \"  \"\n");
        assert!(format!("{:#}", parse(&empty, Path::new("c.yaml")).unwrap_err()).contains("must not be empty"));

        let dup = SAMPLE
            .replace("      - url: \"http://10.0.0.1:1/\"\n", "      - url: \"http://10.0.0.1:1/\"\n        name: gpu\n")
            .replace("        weight: 3\n", "        weight: 3\n        name: gpu\n");
        assert!(format!("{:#}", parse(&dup, Path::new("c.yaml")).unwrap_err()).contains("duplicate backend name"));

        let fb = named.replace("        weight: 3\n", "        weight: 3\n    fallback:\n      url: \"http://127.0.0.1:9\"\n      name: cpu\n");
        let c = parse(&fb, Path::new("c.yaml")).unwrap();
        assert_eq!(c.embedding.fallback.unwrap().name.as_deref(), Some("cpu"));
    }
}
