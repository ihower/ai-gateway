//! 後端池：後端狀態、加權輪流挑選與拆分比例（SPEC §4.2、§8.1、§8.2）。

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::config::{Config, ServiceConfig, ServiceKind, Tuning};

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

pub fn now_ms() -> u64 {
    START.elapsed().as_millis() as u64
}

/// 延遲分佈的 bucket 上界（秒），對應 Prometheus histogram。
pub const LATENCY_BUCKETS: [f64; 12] = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

/// 累計統計；reload 後 URL 相同的後端沿用同一份。
#[derive(Default)]
pub struct BackendStats {
    pub requests: AtomicU64,
    /// 成功處理的筆數（embedding 的 input、rerank 的 document 或切段）；拆分時各後端只計自己那一份。
    pub items: AtomicU64,
    pub errors: AtomicU64,
    pub inflight: AtomicI64,
    pub latency_buckets: [AtomicU64; LATENCY_BUCKETS.len()],
    pub latency_sum_micros: AtomicU64,
    pub latency_count: AtomicU64,
}

impl BackendStats {
    /// 累計數字歸零（`ai-gateway reset`）。`inflight` 是即時數量，不歸零，否則進行中的 request 結束時會變成負數。
    pub fn reset(&self) {
        self.requests.store(0, Ordering::Relaxed);
        self.items.store(0, Ordering::Relaxed);
        self.errors.store(0, Ordering::Relaxed);
        for b in &self.latency_buckets {
            b.store(0, Ordering::Relaxed);
        }
        self.latency_sum_micros.store(0, Ordering::Relaxed);
        self.latency_count.store(0, Ordering::Relaxed);
    }

    fn observe(&self, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        if let Some(i) = LATENCY_BUCKETS.iter().position(|b| secs <= *b) {
            self.latency_buckets[i].fetch_add(1, Ordering::Relaxed);
        }
        self.latency_sum_micros.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        self.latency_count.fetch_add(1, Ordering::Relaxed);
    }
}

/// 手動停用時 `status` 顯示的原因。
pub const MANUAL_REASON: &str = "disabled manually";

/// 一次對後端的呼叫期間持有；drop 時更新 in-flight 數與延遲。
pub struct InflightGuard {
    stats: Arc<BackendStats>,
    started: Instant,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.stats.inflight.fetch_sub(1, Ordering::Relaxed);
        self.stats.observe(self.started.elapsed());
    }
}

pub struct Backend {
    /// 所屬後端池的名稱（`embedding`、`chat/ocr` 等），用於日誌。
    pub service: String,
    pub url: String,
    /// 顯示用名稱；設定未填時等於 url。
    pub name: String,
    pub weight: u32,
    /// 啟動 / reload 時探測失敗的原因；`Some` 表示停用，直到下次 reload。
    pub disabled: Option<String>,
    /// 以 `ai-gateway disable` 手動停用，直到下次 reload 重新探測。
    manually_disabled: AtomicBool,
    /// 以 `ai-gateway enable` 強制啟用，忽略探測失敗的 `disabled`，直到下次 reload 重新探測。
    probe_overridden: AtomicBool,
    /// 只在所有一般後端都失效時使用（SPEC §8.6）。
    pub fallback: bool,
    /// 覆寫 service 的 `request_timeout_ms`。
    pub request_timeout_ms: Option<u64>,
    /// 可接受的輸入字元數上限；`None` = 不限制。
    pub max_input_chars: Option<usize>,
    consecutive_failures: AtomicU32,
    unhealthy_until_ms: AtomicU64,
    /// 最近一次成功回應的時間（unix ms），用來判斷逾時是過載還是後端卡死。
    last_success_ms: AtomicU64,
    pub stats: Arc<BackendStats>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendState {
    Enabled,
    Unhealthy,
    Disabled,
}

impl Backend {
    pub fn new(service: &str, url: String, weight: u32, disabled: Option<String>, stats: Arc<BackendStats>) -> Self {
        Backend {
            service: service.to_string(),
            name: url.clone(),
            url,
            weight,
            disabled,
            manually_disabled: AtomicBool::new(false),
            probe_overridden: AtomicBool::new(false),
            fallback: false,
            request_timeout_ms: None,
            max_input_chars: None,
            consecutive_failures: AtomicU32::new(0),
            unhealthy_until_ms: AtomicU64::new(0),
            last_success_ms: AtomicU64::new(0),
            stats,
        }
    }

    pub fn with_name(mut self, name: Option<&str>) -> Self {
        if let Some(n) = name {
            self.name = n.to_string();
        }
        self
    }

    pub fn with_max_input_chars(mut self, limit: Option<usize>) -> Self {
        self.max_input_chars = limit;
        self
    }

    /// 輸入 `chars` 個字元是否在這個後端的上限內。
    pub fn accepts(&self, chars: usize) -> bool {
        self.max_input_chars.is_none_or(|max| chars <= max)
    }

    pub fn into_fallback(mut self, request_timeout_ms: Option<u64>) -> Self {
        self.fallback = true;
        self.request_timeout_ms = request_timeout_ms;
        self
    }

    pub fn is_manually_disabled(&self) -> bool {
        self.manually_disabled.load(Ordering::Relaxed)
    }

    /// 手動停用，回傳是否有變更（原本未手動停用）。進行中的 request 不受影響，只影響之後的挑選。
    pub fn disable_manually(&self) -> bool {
        !self.manually_disabled.swap(true, Ordering::Relaxed)
    }

    /// 強制啟用，回傳是否有變更（原本為停用或 unhealthy）：解除手動停用、忽略探測失敗，並清除 unhealthy 狀態與連續失敗次數。
    /// 用於探測時後端只是排隊過久沒回應而被誤判失效的情況；效果持續到下次 reload 重新探測。
    pub fn enable_manually(&self) -> bool {
        let was = self.state() != BackendState::Enabled;
        self.manually_disabled.store(false, Ordering::Relaxed);
        if self.disabled.is_some() {
            self.probe_overridden.store(true, Ordering::Relaxed);
        }
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.unhealthy_until_ms.store(0, Ordering::Relaxed);
        was
    }

    /// 探測失敗而未被強制啟用時的原因。
    fn probe_failure(&self) -> Option<&String> {
        self.disabled.as_ref().filter(|_| !self.probe_overridden.load(Ordering::Relaxed))
    }

    /// 探測失敗（未被強制啟用）或手動停用。
    pub fn is_disabled(&self) -> bool {
        self.probe_failure().is_some() || self.is_manually_disabled()
    }

    /// 停用原因：探測失敗優先，其次為手動停用。
    pub fn disabled_reason(&self) -> Option<String> {
        self.probe_failure().cloned().or_else(|| self.is_manually_disabled().then(|| MANUAL_REASON.to_string()))
    }

    pub fn state(&self) -> BackendState {
        if self.is_disabled() {
            BackendState::Disabled
        } else if self.unhealthy_until_ms.load(Ordering::Relaxed) > now_ms() {
            BackendState::Unhealthy
        } else {
            BackendState::Enabled
        }
    }

    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures.load(Ordering::Relaxed)
    }

    pub fn start_call(&self) -> InflightGuard {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        self.stats.inflight.fetch_add(1, Ordering::Relaxed);
        InflightGuard { stats: self.stats.clone(), started: Instant::now() }
    }

    /// 記錄這次呼叫成功處理的筆數。
    pub fn record_items(&self, n: usize) {
        self.stats.items.fetch_add(n as u64, Ordering::Relaxed);
    }

    pub fn record_success(&self) {
        self.last_success_ms.fetch_max(now_ms(), Ordering::Relaxed);
        if self.consecutive_failures.swap(0, Ordering::Relaxed) != 0 {
            self.unhealthy_until_ms.store(0, Ordering::Relaxed);
        }
    }

    /// 逾時：若這段等待期間同一後端仍有其他 request 成功完成，代表後端活著只是過載排隊，
    /// 只計入 errors，不累積連續失敗次數（避免尖峰時把後端踢出、讓剩下的後端更塞）；
    /// 等待期間完全沒有成功回應才視為後端失效，照一般失敗處理。
    pub fn record_timeout(&self, tuning: &Tuning, started_ms: u64) {
        if self.last_success_ms.load(Ordering::Relaxed) >= started_ms {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(service = %self.service, backend = %self.url, "timeout while backend still serving; treated as overload");
        } else {
            self.record_failure(tuning, "timeout");
        }
    }

    /// 連續失敗達門檻即標記為 unhealthy；冷卻結束後若再失敗，計數仍在門檻以上，會立即再次標記。
    pub fn record_failure(&self, tuning: &Tuning, reason: &str) {
        self.stats.errors.fetch_add(1, Ordering::Relaxed);
        let n = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if n >= tuning.unhealthy_threshold {
            let now = now_ms();
            let until = now + tuning.unhealthy_cooldown_secs * 1000;
            let prev = self.unhealthy_until_ms.swap(until, Ordering::Relaxed);
            if prev <= now {
                tracing::warn!(service = %self.service, backend = %self.url, consecutive_failures = n,
                    cooldown_secs = tuning.unhealthy_cooldown_secs, reason, "backend marked unhealthy");
            }
        }
    }
}

pub struct ServicePool {
    pub kind: ServiceKind,
    /// 後端池名稱：`embedding`、`reranker`、`decision`，chat 群組為 `chat/<group>`。
    pub name: String,
    pub tuning: Tuning,
    pub probe_model: Option<String>,
    /// 一般後端在前，fallback（若有）排在最後。
    pub backends: Vec<Arc<Backend>>,
    pub client: reqwest::Client,
    /// 平滑加權輪流的排程（後端索引序列）。
    schedule: Vec<usize>,
    rr: AtomicUsize,
}

impl ServicePool {
    pub fn new(kind: ServiceKind, name: &str, cfg: &ServiceConfig, backends: Vec<Arc<Backend>>) -> Self {
        debug_assert!(backends.iter().rev().skip(1).all(|b| !b.fallback), "fallback must be last");
        let weights: Vec<u32> = backends.iter().filter(|b| !b.fallback).map(|b| b.weight).collect();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(cfg.tuning.connect_timeout_ms))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(256)
            .tcp_nodelay(true)
            .build()
            .expect("reqwest client");
        ServicePool {
            kind,
            name: name.to_string(),
            tuning: cfg.tuning.clone(),
            probe_model: cfg.probe_model.clone(),
            backends,
            client,
            schedule: smooth_wrr_schedule(&weights),
            rr: AtomicUsize::new(0),
        }
    }

    /// 可被選中的一般後端：啟用中且健康者；若全部不健康，有 fallback 時回空（改用 fallback），
    /// 否則退回所有啟用中的後端（SPEC §8.1）。
    pub fn eligible(&self, exclude: &[usize]) -> Vec<usize> {
        self.eligible_for(exclude, 0)
    }

    /// 同 `eligible`，但只考慮輸入上限容得下 `chars` 個字元的後端；放不下的後端視同不存在。
    pub fn eligible_for(&self, exclude: &[usize], chars: usize) -> Vec<usize> {
        let enabled: Vec<usize> = (0..self.backends.len())
            .filter(|i| {
                let b = &self.backends[*i];
                !b.fallback && !b.is_disabled() && b.accepts(chars) && !exclude.contains(i)
            })
            .collect();
        let healthy: Vec<usize> =
            enabled.iter().copied().filter(|i| self.backends[*i].state() == BackendState::Enabled).collect();
        if !healthy.is_empty() || self.fallback_for(chars).is_some() { healthy } else { enabled }
    }

    /// 未停用的 fallback 後端索引。fallback 是最後手段，unhealthy 時仍會使用。
    pub fn fallback(&self) -> Option<usize> {
        self.fallback_for(0)
    }

    /// 同 `fallback`，但輸入上限須容得下 `chars` 個字元。
    pub fn fallback_for(&self, chars: usize) -> Option<usize> {
        self.backends.iter().position(|b| b.fallback && !b.is_disabled() && b.accepts(chars))
    }

    /// 是否有任何後端設定了輸入上限；沒有時不必計算 request 的字元數。
    pub fn has_input_limits(&self) -> bool {
        self.backends.iter().any(|b| b.max_input_chars.is_some())
    }

    /// 依加權輪流挑出最多 `k` 個不重複的後端。
    pub fn pick(&self, k: usize, exclude: &[usize]) -> Vec<usize> {
        self.pick_for(k, exclude, 0)
    }

    /// 同 `pick`，但只挑輸入上限容得下 `chars` 個字元的後端。
    pub fn pick_for(&self, k: usize, exclude: &[usize], chars: usize) -> Vec<usize> {
        let eligible = self.eligible_for(exclude, chars);
        let k = k.min(eligible.len());
        let mut chosen = Vec::with_capacity(k);
        if k == 0 {
            return chosen;
        }
        // 排程只能包含可選的後端：若沿用全體排程再跳過不可用者，被跳過的輪次會全落到
        // 排程上的下一台，比例就偏了（例如 1:1:1 停掉第一台會變成 2:1 而非 1:1）。
        let subset;
        let schedule: &[usize] = if eligible.len() == self.primary_count() {
            &self.schedule
        } else {
            let weights: Vec<u32> = eligible.iter().map(|i| self.backends[*i].weight).collect();
            subset = smooth_wrr_schedule(&weights).into_iter().map(|j| eligible[j]).collect::<Vec<_>>();
            &subset
        };
        let start = self.rr.fetch_add(1, Ordering::Relaxed);
        for step in 0..schedule.len() {
            let idx = schedule[(start + step) % schedule.len()];
            if eligible.contains(&idx) && !chosen.contains(&idx) {
                chosen.push(idx);
                if chosen.len() == k {
                    break;
                }
            }
        }
        chosen
    }

    /// 一般後端（非 fallback）數量；一般後端排在前面，索引為 `0..primary_count`。
    fn primary_count(&self) -> usize {
        self.backends.iter().filter(|b| !b.fallback).count()
    }

    pub fn has_usable(&self) -> bool {
        self.backends.iter().any(|b| b.state() == BackendState::Enabled)
    }
}

/// nginx 的平滑加權輪流：權重 {a:3, b:1} 產生 a a b a 而非 a a a b。
/// 權重先除以最大公因數，排程長度不受權重絕對值影響（50:50 與 1:1 相同）。
pub fn smooth_wrr_schedule(weights: &[u32]) -> Vec<usize> {
    let g = weights.iter().fold(0u32, |a, &b| gcd(a, b)).max(1);
    let weights: Vec<u32> = weights.iter().map(|w| w / g).collect();
    let weights = &weights[..];
    let total: i64 = weights.iter().map(|w| *w as i64).sum();
    let mut current = vec![0i64; weights.len()];
    let mut schedule = Vec::with_capacity(total as usize);
    for _ in 0..total {
        for (c, w) in current.iter_mut().zip(weights) {
            *c += *w as i64;
        }
        let best = (0..weights.len()).max_by_key(|i| (current[*i], std::cmp::Reverse(*i))).unwrap();
        current[best] -= total;
        schedule.push(best);
    }
    schedule
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// 依權重把 `n` 筆切成連續區段的筆數（最大餘數法），各份差距最小。
pub fn split_sizes(n: usize, weights: &[u32]) -> Vec<usize> {
    let total: u64 = weights.iter().map(|w| *w as u64).sum();
    let mut sizes: Vec<usize> = weights.iter().map(|w| (n as u64 * *w as u64 / total) as usize).collect();
    let mut remainders: Vec<(u64, usize)> =
        weights.iter().enumerate().map(|(i, w)| (n as u64 * *w as u64 % total, i)).collect();
    // 餘數大者優先；相同時前面的後端優先（挑選順序已依輪流輪替）
    remainders.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut left = n - sizes.iter().sum::<usize>();
    for (_, i) in remainders {
        if left == 0 {
            break;
        }
        sizes[i] += 1;
        left -= 1;
    }
    sizes
}

pub struct Pool {
    pub version: u64,
    pub loaded_at_unix: u64,
    pub config: Arc<Config>,
    pub embedding: ServicePool,
    pub reranker: ServicePool,
    pub decision: ServicePool,
    /// chat 群組名稱 → 後端池；未設定 chat 時為空。
    pub chat: BTreeMap<String, ServicePool>,
}

impl Pool {
    /// 所有後端池：embedding、reranker、decision，再依名稱排序的 chat 群組。
    pub fn services(&self) -> impl Iterator<Item = &ServicePool> + '_ {
        [&self.embedding, &self.reranker, &self.decision].into_iter().chain(self.chat.values())
    }

    /// 以名稱（`embedding`、`chat/ocr` 等）找後端池。
    pub fn service(&self, name: &str) -> Option<&ServicePool> {
        self.services().find(|s| s.name == name)
    }

    /// request 的 `model` 所屬 chat 群組的後端池。
    pub fn chat_for_model(&self, model: &str) -> Option<&ServicePool> {
        self.chat.get(self.config.chat.group_of(model)?)
    }

    pub fn stats_by_url(&self) -> HashMap<(String, String), Arc<BackendStats>> {
        self.services()
            .flat_map(|s| s.backends.iter().map(move |b| ((s.name.clone(), b.url.clone()), b.stats.clone())))
            .collect()
    }

    /// 將所有後端（含 fallback）的累計統計歸零。
    pub fn reset_stats(&self) {
        for s in self.services() {
            for b in &s.backends {
                b.stats.reset();
            }
        }
    }

    /// 所有後端與其編號（從 1 起的流水號），順序同 `status` 輸出：後端池依名稱排序，其內依設定順序（fallback 在最後）。
    /// 設定變動後 reload 編號可能改變。
    pub fn numbered(&self) -> Vec<(u32, &ServicePool, &Arc<Backend>)> {
        let mut services: Vec<&ServicePool> = self.services().collect();
        services.sort_by(|a, b| a.name.cmp(&b.name));
        services.into_iter().flat_map(|s| s.backends.iter().map(move |b| (s, b))).zip(1..).map(|((s, b), id)| (id, s, b)).collect()
    }

    pub fn status(&self) -> PoolStatus {
        let numbered = self.numbered();
        let services = self
            .services()
            .map(|svc| {
                let backends = numbered
                    .iter()
                    .filter(|(_, s, _)| s.name == svc.name)
                    .map(|(id, _, b)| BackendStatus {
                        id: *id,
                        name: b.name.clone(),
                        url: b.url.clone(),
                        fallback: b.fallback,
                        weight: b.weight,
                        state: b.state(),
                        reason: b.disabled_reason(),
                        consecutive_failures: b.consecutive_failures(),
                        inflight: b.stats.inflight.load(Ordering::Relaxed),
                        requests: b.stats.requests.load(Ordering::Relaxed),
                        items: b.stats.items.load(Ordering::Relaxed),
                        errors: b.stats.errors.load(Ordering::Relaxed),
                    })
                    .collect();
                (svc.name.clone(), backends)
            })
            .collect();
        PoolStatus {
            version: self.version,
            loaded_at_unix: self.loaded_at_unix,
            config_path: self.config.path.display().to_string(),
            services,
        }
    }
}

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct PoolStatus {
    pub version: u64,
    pub loaded_at_unix: u64,
    pub config_path: String,
    pub services: std::collections::BTreeMap<String, Vec<BackendStatus>>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct BackendStatus {
    /// 供 `ai-gateway disable <id>` 使用的流水號；舊版 gateway 的回應沒有此欄位。
    #[serde(default)]
    pub id: u32,
    /// 舊版 gateway 的回應沒有此欄位，CLI 讀取時預設為空字串並改顯示 url。
    #[serde(default)]
    pub name: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fallback: bool,
    pub weight: u32,
    pub state: BackendState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub consecutive_failures: u32,
    pub inflight: i64,
    pub requests: u64,
    /// 舊版 gateway 的回應沒有此欄位。
    #[serde(default)]
    pub items: u64,
    pub errors: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BackendConfig;

    fn pool(weights: &[u32], disabled: &[usize]) -> ServicePool {
        pool_with_fallback(weights, disabled, None)
    }

    /// `fallback`：`Some(停用原因)`，`Some(None)` 為啟用中的 fallback。
    fn pool_with_fallback(weights: &[u32], disabled: &[usize], fallback: Option<Option<&str>>) -> ServicePool {
        let cfg = ServiceConfig {
            tuning: Tuning::default(),
            probe_model: None,
            models: Vec::new(),
            backends: weights.iter().enumerate().map(|(i, w)| BackendConfig { url: format!("http://b{i}"), name: None, weight: *w, max_input_chars: None }).collect(),
            fallback: None,
            chunking: None,
        };
        let mut backends: Vec<Arc<Backend>> = cfg
            .backends
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let reason = disabled.contains(&i).then(|| "down".to_string());
                Arc::new(Backend::new("embedding", b.url.clone(), b.weight, reason, Default::default()))
            })
            .collect();
        if let Some(reason) = fallback {
            let b = Backend::new("embedding", "http://fb".into(), 1, reason.map(String::from), Default::default());
            backends.push(Arc::new(b.into_fallback(None)));
        }
        ServicePool::new(ServiceKind::Embedding, "embedding", &cfg, backends)
    }

    #[test]
    fn smooth_schedule_interleaves() {
        assert_eq!(smooth_wrr_schedule(&[1, 1]), vec![0, 1]);
        assert_eq!(smooth_wrr_schedule(&[3, 1]), vec![0, 0, 1, 0]);
    }

    #[test]
    fn weighted_pick_follows_ratio() {
        let p = pool(&[45, 55], &[]);
        let mut counts = [0; 2];
        for _ in 0..100 {
            counts[p.pick(1, &[])[0]] += 1;
        }
        assert_eq!(counts, [45, 55]);
        // 平滑分佈：任意連續 20 次的比例也接近 9:11，不會先連續打同一台
        let first20 = smooth_wrr_schedule(&[45, 55])[..20].iter().filter(|i| **i == 0).count();
        assert!((8..=10).contains(&first20), "{first20}");
    }

    #[test]
    fn pick_keeps_ratio_when_a_backend_is_disabled() {
        let p = pool(&[50, 50, 50], &[0]);
        let mut counts = [0; 3];
        for _ in 0..100 {
            counts[p.pick(1, &[])[0]] += 1;
        }
        assert_eq!(counts, [0, 50, 50]);

        let p = pool(&[1, 2, 3], &[1]);
        let mut counts = [0; 3];
        for _ in 0..40 {
            counts[p.pick(1, &[])[0]] += 1;
        }
        assert_eq!(counts, [10, 0, 30]);
    }

    #[test]
    fn split_sizes_are_balanced() {
        assert_eq!(split_sizes(5, &[1, 1]), vec![3, 2]);
        assert_eq!(split_sizes(2, &[1, 1]), vec![1, 1]);
        assert_eq!(split_sizes(7, &[1, 1, 1]), vec![3, 2, 2]);
        assert_eq!(split_sizes(8, &[3, 1]), vec![6, 2]);
        assert_eq!(split_sizes(20, &[45, 55]), vec![9, 11]);
        assert_eq!(split_sizes(100, &[55, 45]), vec![55, 45]);
        assert_eq!(split_sizes(10, &[1, 1]).iter().sum::<usize>(), 10);
    }

    #[test]
    fn pick_rotates_and_skips_disabled() {
        let p = pool(&[1, 1], &[]);
        assert_eq!(p.pick(1, &[]), vec![0]);
        assert_eq!(p.pick(1, &[]), vec![1]);
        assert_eq!(p.pick(2, &[]), vec![0, 1]);
        assert_eq!(p.pick(2, &[]), vec![1, 0]);
        assert_eq!(p.pick(1, &[0]), vec![1]);

        let p = pool(&[1, 1], &[0]);
        assert_eq!(p.pick(2, &[]), vec![1]);
        let p = pool(&[1], &[0]);
        assert!(p.pick(1, &[]).is_empty());
    }

    #[test]
    fn input_limit_excludes_backends_that_cannot_fit() {
        let mut p = pool_with_fallback(&[1, 1], &[], Some(None));
        let limits = [Some(10), None, Some(5)];
        for (b, limit) in p.backends.iter_mut().zip(limits) {
            Arc::get_mut(b).unwrap().max_input_chars = limit;
        }
        assert!(p.has_input_limits());
        assert_eq!(p.eligible_for(&[], 10), vec![0, 1]);
        assert_eq!(p.eligible_for(&[], 11), vec![1]);
        for _ in 0..3 {
            assert_eq!(p.pick_for(2, &[], 11), vec![1]);
        }
        // fallback 也要放得下
        assert_eq!(p.fallback_for(5), Some(2));
        assert_eq!(p.fallback_for(6), None);
        // 放得下的只剩 unhealthy 的後端、且 fallback 放不下 → 仍勉強嘗試
        let t = Tuning::default();
        for _ in 0..3 {
            p.backends[1].record_failure(&t, "x");
        }
        assert_eq!(p.eligible_for(&[], 11), vec![1]);
        assert!(p.eligible_for(&[], 5).contains(&0));
    }

    #[test]
    fn manual_disable_excludes_backend() {
        let p = pool_with_fallback(&[1, 1], &[], Some(None));
        assert!(p.backends[0].disable_manually());
        assert!(!p.backends[0].disable_manually());
        assert_eq!(p.backends[0].state(), BackendState::Disabled);
        assert_eq!(p.backends[0].disabled_reason().as_deref(), Some(MANUAL_REASON));
        assert_eq!(p.eligible(&[]), vec![1]);
        // 一般後端全部手動停用 → 改用 fallback
        p.backends[1].disable_manually();
        assert!(p.pick(1, &[]).is_empty());
        assert_eq!(p.fallback(), Some(2));
        p.backends[2].disable_manually();
        assert_eq!(p.fallback(), None);
        assert!(!p.has_usable());
        // 探測失敗的原因優先顯示
        let p = pool(&[1], &[0]);
        p.backends[0].disable_manually();
        assert_eq!(p.backends[0].disabled_reason().as_deref(), Some("down"));
    }

    #[test]
    fn manual_enable_overrides_probe_failure_and_unhealthy() {
        let tuning = Tuning { unhealthy_threshold: 1, ..Tuning::default() };
        // 探測失敗 + 手動停用 → 強制啟用後兩者都解除
        let p = pool(&[1, 1], &[0]);
        p.backends[0].disable_manually();
        assert!(p.backends[0].enable_manually());
        assert_eq!(p.backends[0].state(), BackendState::Enabled);
        assert_eq!(p.backends[0].disabled_reason(), None);
        assert_eq!(p.eligible(&[]), vec![0, 1]);
        assert!(!p.backends[0].enable_manually());
        // 之後仍可再手動停用
        p.backends[0].disable_manually();
        assert_eq!(p.backends[0].disabled_reason().as_deref(), Some(MANUAL_REASON));
        // unhealthy → 清除冷卻與連續失敗次數
        p.backends[1].record_failure(&tuning, "boom");
        assert_eq!(p.backends[1].state(), BackendState::Unhealthy);
        assert!(p.backends[1].enable_manually());
        assert_eq!(p.backends[1].state(), BackendState::Enabled);
        assert_eq!(p.backends[1].consecutive_failures(), 0);
    }

    #[test]
    fn unhealthy_after_threshold_and_fallback() {
        let p = pool(&[1, 1], &[]);
        let t = Tuning::default();
        p.backends[0].record_failure(&t, "x");
        p.backends[0].record_failure(&t, "x");
        assert_eq!(p.backends[0].state(), BackendState::Enabled);
        p.backends[0].record_failure(&t, "x");
        assert_eq!(p.backends[0].state(), BackendState::Unhealthy);
        assert_eq!(p.eligible(&[]), vec![1]);
        // 全部不健康時仍可選
        for _ in 0..3 {
            p.backends[1].record_failure(&t, "x");
        }
        assert_eq!(p.eligible(&[]), vec![0, 1]);
        p.backends[0].record_success();
        assert_eq!(p.backends[0].state(), BackendState::Enabled);
    }

    #[test]
    fn overload_timeout_does_not_mark_unhealthy() {
        let p = pool(&[1], &[]);
        let t = Tuning::default();
        let started = now_ms();
        p.backends[0].record_success();
        // 等待期間後端仍有成功回應 → 視為過載，不累積連續失敗
        for _ in 0..5 {
            p.backends[0].record_timeout(&t, started);
        }
        assert_eq!(p.backends[0].consecutive_failures(), 0);
        assert_eq!(p.backends[0].state(), BackendState::Enabled);
        assert_eq!(p.backends[0].stats.errors.load(Ordering::Relaxed), 5);
        // 等待期間沒有任何成功回應 → 視為後端失效
        let later = now_ms() + 1;
        for _ in 0..3 {
            p.backends[0].record_timeout(&t, later);
        }
        assert_eq!(p.backends[0].state(), BackendState::Unhealthy);
    }

    #[test]
    fn fallback_only_when_primaries_fail() {
        let p = pool_with_fallback(&[1, 1], &[], Some(None));
        assert_eq!(p.fallback(), Some(2));
        // fallback 不參與輪流
        for _ in 0..4 {
            assert!(!p.pick(3, &[]).contains(&2));
        }
        let t = Tuning::default();
        for _ in 0..3 {
            p.backends[0].record_failure(&t, "x");
        }
        assert_eq!(p.eligible(&[]), vec![1]);
        // 一般後端全部不健康 → 不再勉強嘗試，改用 fallback
        for _ in 0..3 {
            p.backends[1].record_failure(&t, "x");
        }
        assert!(p.eligible(&[]).is_empty());
        // fallback 不健康仍可用（最後手段）
        for _ in 0..3 {
            p.backends[2].record_failure(&t, "x");
        }
        assert_eq!(p.fallback(), Some(2));

        let p = pool_with_fallback(&[1, 1], &[0, 1], Some(None));
        assert!(p.pick(1, &[]).is_empty());
        assert!(p.has_usable());
        // fallback 停用時維持原本行為
        let p = pool_with_fallback(&[1], &[], Some(Some("down")));
        assert_eq!(p.fallback(), None);
        p.backends[0].record_failure(&t, "x");
        for _ in 0..3 {
            p.backends[0].record_failure(&t, "x");
        }
        assert_eq!(p.eligible(&[]), vec![0]);
    }
}
