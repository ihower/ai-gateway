# AI Gateway 規格書

以 Rust 實作的高效能 API Gateway，前置四類推論後端（chat 為選填）：

| 服務 | 對外格式 | 分流策略 |
|------|----------|----------|
| Embedding | OpenAI `/v1/embeddings` | 多筆 input **平分**到各後端，合併回應 |
| Reranker | Cohere v2 `/v2/rerank` | documents **平分**到各後端，依分數合併排序 |
| Decision | Jev 格式（= Clef SystemOne，`/v1/systemone`） | 整個 request **輪流**分派到單一後端 |
| Chat（選填） | OpenAI `/v1/chat/completions` | 整個 request **輪流**分派到單一後端，串流轉發（含 SSE） |

---

## 1. 整體架構

```
            ┌──────────────────────── ai-gateway ────────────────────────┐
client ───▶ │ axum router ─▶ handler ─▶ splitter ─▶ BackendPool (ArcSwap) │ ─▶ backends
            │                    ◀── merger ◀── 並行 fan-out (tokio) ◀──   │
            └────────────────────────────────────────────────────────────┘
```

- Runtime：`tokio` + `axum`（server）+ `reqwest`（HTTP client，keep-alive 連線池）
- 設定：`serde_yaml` 讀取 `config.yaml`
- 後端池：`arc-swap` 保存目前的 `Arc<BackendPool>`，reload 時原子替換
- 日誌：`tracing`，JSON 格式輸出到 stdout，並寫到日誌檔（`--log-dir`，預設 `logs/`，每日切檔；access log 依 service 分檔，見 §9.1）；每個 request 一行 access log（見 §9.1）

---

## 2. 設定檔 `config.yaml`

App 啟動時載入；路徑預設 `./config.yaml`，可用 `--config <path>` 或環境變數 `AI_GATEWAY_CONFIG` 指定。

```yaml
server:
  listen: "0.0.0.0:8080"
  admin_listen: "127.0.0.1:8081"     # 管理端點（唯讀查詢），只綁 localhost
  control_socket: "/run/ai-gateway/control.sock"  # CLI reload / status 使用，權限 0600
  shutdown_timeout_secs: 60          # 優雅關閉時等待 in-flight request 的上限

defaults:
  connect_timeout_ms: 1000
  request_timeout_ms: 30000
  max_retries: 1                     # 後端失敗時，改送其他後端的次數
  unhealthy_threshold: 3             # 連續失敗幾次才標記為 unhealthy
  unhealthy_cooldown_secs: 600       # 標記為 unhealthy 後跳過該後端的時間（10 分鐘）

probe:                               # 啟動 / reload 時的探測：對每個後端實際打一次 API（見 §8.2）
  timeout_ms: 10000                  # 單一後端探測逾時（含一次推論時間）

services:
  embedding:
    probe_model: null                # 探測請求帶的 model 欄位；null = 不帶
    backends:
      - url: "http://127.0.0.1:12351"
      - url: "http://127.0.0.1:12352"
    fallback:                        # 選填，每種 service 都可設定；見 §8.6
      url: "http://127.0.0.1:12359"
      request_timeout_ms: 120000     # 覆寫 request_timeout_ms

  reranker:
    probe_model: null
    chunking:                        # 選填，只有 reranker 可設；長文件切段（見 §5.4）
      max_chars: 2000
      overlap_chars: 200
    backends:
      - url: "http://127.0.0.1:12361"
        weight: 1                    # 範例採相同權重，可依後端容量調整
      - url: "http://127.0.0.1:12362"
        weight: 1

  decision:
    probe_model: null
    backends:
      - url: "http://127.0.0.1:12371"
        weight: 1                    # 範例採相同權重，可依後端容量調整
      - url: "http://127.0.0.1:12372"
        weight: 1

  chat:                              # 選填；依 request 的 model 分組（見 §6.5）。不設定則 /v1/chat/completions 一律回 404
    request_timeout_ms: 300000       # 各組的預設值（可寫 defaults 的任一欄位），組內可覆寫；含串流傳輸的整段時間
    groups:
      vision:                        # 組名：a-z、0-9、-、_；後端池名稱為 chat/vision
        models: ["my-vision-model"]  # 必填；model 完全相同才分到這組，不可與其他組重複；探測時用第一個
        backends:
          - url: "http://127.0.0.1:12381"
      translate:
        models: ["my-translate-model"]
        request_timeout_ms: 600000
        backends:
          - url: "http://127.0.0.1:12382"

  decision_reranker:                 # 選填；不設定則 /decision/v2/rerank 回 404（見 §6.4）
    state_template: "Query: {query}\n\nDocument: {document}"
    instructions: "Does the document contain information that helps answer the query?"
    model: null
    max_documents: 1000
    max_concurrency: null            # null = 不限制
    max_document_chars: null         # null = 不截斷；與 chunking 擇一
    use_fallback: true               # 失敗時整包改送 services.decision.fallback
    chunking: null                   # 同 reranker 的 chunking；null = 不切段；與 max_document_chars 擇一（見 §5.4、§6.4）
```

- 每個 backend 可選填 `weight`（預設 1），用於拆分比例與輪流權重。
- 每個 backend 與 fallback 可選填 `name`，只用於顯示：`ai-gateway status` 顯示為 `name (url)`，`/admin/backends` 與 `status --json` 多一個 `name` 欄位；未填時等於 url。前後空白會去除，不可為空字串，同一 service 內不可重複。統計仍以 url 識別，改 name 後 reload 不會讓計數歸零。
- decision 與 chat 的 backend 與 fallback 可選填 `max_input_chars`：此後端可接受的輸入字元數上限（用於 context window 較小的後端），見 §8.1。embedding / reranker 不支援（設定會拒絕啟動），它們由 gateway 拆分並另有 chunking。
- 每個 service 可覆寫 `defaults` 的任一欄位（例如 reranker 的 `request_timeout_ms` 較長）。
- 啟動時驗證：URL 格式正確且為 `http://`（未編入 TLS，不支援 `https://` 後端）、每個 service 至少一個 backend（`chat` 可整段省略，但有寫就必須至少一組，每組至少一個 model 與一個 backend；chat 群組不接受 `probe_model`，固定以 `models` 的第一個探測）；驗證失敗則拒絕啟動（reload 時則保留舊設定，見 §7）。
- 「後端連不上」**不算**設定錯誤：該後端會被停用（`disabled`），不影響啟動或 reload（見 §8.2）。

---

## 3. 對外 API 端點總覽

### 3.1 業務端點（`server.listen`）

| Method | Path | 說明 |
|--------|------|------|
| POST | `/v1/embeddings` | OpenAI 格式 embedding |
| POST | `/v2/rerank` | Cohere v2 格式 rerank |
| POST | `/v1/systemone` | Decision API（Jev / SystemOne 格式，見 §6） |
| POST | `/decision/v2/rerank` | Cohere v2 格式 rerank，以 decision 模型逐筆判斷（見 §6.4） |
| POST | `/v1/chat/completions` | OpenAI 格式 chat completions，依 `model` 分組（選填，見 §6.5） |
| GET  | `/healthz` | Liveness，永遠回 `200 {"status":"ok"}`（draining 時回 `503`） |
| GET  | `/readyz` | Readiness，每個**有設定的** service 至少有一個啟用中的健康後端才回 `200`（chat 每個群組各算一個 service） |
| GET  | `/healthcheck/{service}` | 單一 service 的健康檢查（`embedding` / `reranker` / `decision` / `chat/<組名>`）：至少一個**一般後端**（不含 fallback）為 `enabled` 才回 `200 {"status":"ok","service":…,"healthy":N,"total":M}`，否則 `503`（`status: "unavailable"`）。`chat` 檢查所有群組，**每一組**都正常才回 `200`，另附 `groups: {<組名>: {healthy, total}}`。未知或未設定的 service 回 `404`；draining 時回 `503` |

### 3.2 管理端點（`server.admin_listen`，僅 localhost）

| Method | Path | 說明 |
|--------|------|------|
| GET  | `/admin/backends` | 列出各後端狀態（含 `name`）：`enabled` / `disabled` / `unhealthy`、停用原因、in-flight 數、累計請求/錯誤數 |
| GET  | `/admin/config` | 回傳目前生效的設定與載入時間、設定版本號 |

管理端點只供查詢；**重新載入一律透過 CLI**（§3.3）。

### 3.3 CLI

同一個 binary 提供以下子指令；除 `serve` 外，都是對執行中的 gateway 或設定檔的一次性操作。

| 指令 | 說明 |
|------|------|
| `ai-gateway serve [--config <path>] [--log-dir <dir>] [--log-keep <n>] [--no-log-file]` | 啟動 gateway；日誌除 stdout 外另寫到 `<dir>` 下的檔案（§9.1；UTC 每日切檔，每種檔保留 `n` 個，預設 `logs`、30） |
| `ai-gateway reload [--json]` | 通知執行中的 gateway 重新載入設定，等待完成後印出後端差異與被停用的後端（§7.1） |
| `ai-gateway check [--config <path>]` | 只驗證設定檔並探測所有後端，印出結果，**不影響**執行中的 gateway；適合在 reload 前先檢查 |
| `ai-gateway status [--json]` | 印出執行中 gateway 的設定版本與各後端狀態（見下方 `requests` 與 `items` 的差異） |
| `ai-gateway reset` | 將執行中 gateway 各後端的累計 requests / items / errors / 延遲統計歸零（`inflight` 與健康狀態不變） |
| `ai-gateway shutdown` | 通知執行中的 gateway 優雅關閉，流程同 `SIGTERM`（§7.2）；送出後立即返回，不等 process 結束 |
| `ai-gateway disable <id\|name\|url> [--service <s>]` | 手動停用後端：之後的 request 不再分派給它，進行中的 request 照常完成；狀態顯示 `disabled`（原因 `disabled manually`）。下次 `reload` 重新探測決定是否恢復 |
| `ai-gateway enable <id\|name\|url> [--service <s>]` | 強制啟用後端：解除手動停用、忽略探測失敗造成的 `disabled`，並清除 `unhealthy` 狀態與連續失敗次數。效果持續到下次 `reload` 重新探測 |

- `requests` 是對該後端的呼叫次數（含失敗與重試）；拆分時每個被分到的後端各 +1，與分到幾筆無關。`items` 是該後端**成功**處理的筆數：embedding 為 `input` 數、rerank 為 document 數（有切段時為段數；整包改送 fallback 時為原始 document 數），依權重拆分時看 `items` 才能反映各後端實際分到的量。decision 與 chat 沒有筆數概念，不顯示 `items`。
- `status`（含 `--json` 與 `/admin/backends`）為每個後端顯示編號 `#N`：從 1 起的流水號，順序同 `status` 輸出（service 依名稱排序，其內依設定順序，fallback 在最後）。設定變動後 reload，編號可能改變。
- `disable` 可用編號，或以後端的 `name` / url 比對；以 name / url 指定且未給 `--service` 時套用到所有符合的 service（例如三個 service 共用的 fallback）；`--service` 可為 `chat/<組名>`，`chat` 代表所有 chat 群組，找不到符合者回 exit `1`。手動停用只持續到下次 `reload`（或重啟）：reload 會重新探測所有後端，探測通過即恢復；也可用 `enable` 立即恢復。停用後該 service 已無可用後端時會印出警告（request 會得到 503），但仍會執行。手動停用的 fallback 也不會被使用。
- `enable` 的指定方式同 `disable`。用途是後端其實活著、只是 reload 探測當下排隊過久沒回應而被誤判 `disabled` 的情況（§8.2）；強制啟用不會重新探測，由操作者負責判斷。下次 `reload`（或重啟）重新探測，仍失敗則再次停用。
- `reload` / `status` / `reset` / `shutdown` / `disable` / `enable` 透過 `server.control_socket` 與 gateway 溝通，不經過網路埠。
- 未指定 `--config` 時，這些指令讀取 `--config` / `AI_GATEWAY_CONFIG` / `./config.yaml` 中的 `control_socket` 來找到 gateway。
- Exit code：`0` 成功；`1` 設定錯誤或 reload 失敗（舊設定保留）；`2` 連不到執行中的 gateway。
- 有後端被停用時 reload 仍算成功（exit `0`），但會在輸出中標出。

---

## 4. Embedding API — `POST /v1/embeddings`

### 4.1 Request（OpenAI 格式）

```json
{
  "model": "bge-m3",
  "input": ["text a", "text b", "text c", "text d", "text e"],
  "encoding_format": "float",
  "dimensions": 1024,
  "user": "optional"
}
```

`input` 支援 OpenAI 的四種形式：

| 形式 | 範例 | 視為幾筆 |
|------|------|---------|
| 字串 | `"hello"` | 1 |
| 字串陣列 | `["a","b"]` | N |
| token 陣列 | `[123, 456]` | 1（**不可**拆） |
| token 陣列的陣列 | `[[1,2],[3,4]]` | N |

### 4.2 分流規則

設 N = input 筆數，H = 目前健康後端數。

1. **N = 1**：以輪流（weighted round-robin）挑一個後端，透明轉發，回應原樣回傳。
2. **N > 1**：拆成 K = min(H, N) 份，即使只有 2 筆也會拆到兩台
   - 依**連續區段**切分，各份筆數差不超過 1（有 weight 時依比例），例：N=5, K=2 → `[0..3]`、`[3..5]`
   - 起始後端依輪流指標輪替，避免多出來的那筆總是落在同一台
   - 各份**並行**送出，其餘欄位（`model`、`encoding_format`、`dimensions`、`user`）原樣帶入每個子請求
3. **合併**：
   - `data`：依原始順序串接，每筆 `index` 改寫為原始陣列中的位置（`offset + 子回應 index`）
   - `usage` 內的數值欄位（`prompt_tokens`、`total_tokens` 等）：加總
   - 其餘頂層欄位（`model`、`object`，以及後端額外回傳的欄位，例如 vLLM 的 `created`）：取第一個子回應的值
   - `id`：若後端回應含 `id`，改為 gateway 產生的新 UUID

### 4.3 Response（OpenAI 格式）

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.01, -0.02]},
    {"object": "embedding", "index": 1, "embedding": [0.03, 0.04]}
  ],
  "model": "bge-m3",
  "usage": {"prompt_tokens": 12, "total_tokens": 12}
}
```

`encoding_format: "base64"` 時 `embedding` 為字串，合併邏輯相同（每筆獨立，不需解碼）。

---

## 5. Reranker API — `POST /v2/rerank`

### 5.1 Request（Cohere 格式）

```json
{
  "model": "bge-reranker-v2-m3",
  "query": "What is the capital of France?",
  "documents": ["Paris is ...", "Berlin is ...", "..."],
  "top_n": 3,
  "return_documents": true,
  "max_tokens_per_doc": 4096
}
```

- 只支援 Cohere v2：`documents` 為字串陣列（v1 的 `/v1/rerank` 已移除）。
- 轉送到後端的 `/v2/rerank`。

### 5.2 分流規則

設 N = documents 數，H = 健康後端數。

1. **N = 1 或只有一個健康後端**（K = 1）：輪流挑一個後端，透明轉發。
2. **否則**：依 §4.2 相同規則把 documents 切成 K 份連續區段並行送出
   - 每個子請求的 `query`、`model` 與其他欄位相同
   - `top_n`：子請求帶 `min(top_n, 該份筆數)`（全域前 n 名必然落在各份的前 n 名之中，可減少回傳量）；未指定則不帶
   - `top_n: 0` 視同未指定，回傳全部（與 vLLM 行為一致）
3. **合併**：
   - 每筆結果的 `index` 改寫為 `offset + 子回應 index`
   - 全部結果依 `relevance_score` **由高到低**排序（分數相同時 index 小者在前，確保結果穩定）
   - 若有 `top_n`，取前 `top_n` 筆
   - `return_documents: true` 時，`document` 欄位隨結果一起保留
   - `id`：若後端回應含 `id`，改為 gateway 產生的新 UUID（各份的 id 已無意義）；後端沒有回 `id` 則不加
   - `meta.billed_units.search_units`：加總（若後端有回傳）；`meta.api_version` 取第一個子回應

> **前提**：所有 reranker 後端跑同一個模型，`relevance_score` 可直接比較。

### 5.4 長文件切段（`chunking`）

設定 `services.reranker.chunking` 後，超過 `max_chars` 個字元的 document 會切成多段分別算分，該 document 的分數取各段的**最高分**。未設定則不切段。

- **字元**以 Unicode 字元計算（中文一字算 1），不是 byte 也不是 token。
- **切法**：每段 `max_chars` 字元，起點為 `0, step, 2·step, …`（`step = max_chars − overlap_chars`），直到涵蓋結尾；**最後一段對齊結尾、取滿 `max_chars`**，避免只剩幾個字的尾段（因此它與前一段的重疊可能超過 `overlap_chars`）。不超過 `max_chars` 的 document 不切。`overlap_chars` 預設 0，必須小於 `max_chars`。
- **可切的 document**：字串，或含 `text` 字串的物件（其他欄位保留在每一段）；其他形態原樣送出。
- **流程**：documents 展開成各段後，依 §5.2 的規則拆給各後端（即使只有一份 document、只有一個後端，有切段就必須合併）。合併時每段收回所屬的原始 document，`index` 為原始 index，分數取最高；若結果帶 `document`，`text` 換回原文。之後才排序、套用 `top_n`。
- **子請求不帶 `top_n`**：同一份 document 的多段可能同時擠進前 n 名，§5.2 依各份前 n 名縮減的前提不成立。
- **計量**：`meta.billed_units`、`usage` 照 §5.2 加總，反映實際送出的段數。
- **Fallback**：任一份失敗而整包改送 fallback（§8.6）時，送出的是**原始、未切段**的 request；一般後端都不可用時也一樣。fallback 本來就是不同模型，且會自行處理長文件。
- access log 另記 `chunks`（實際送出的段數，§9.1）。

### 5.3 Response（Cohere 格式）

```json
{
  "id": "6f1c...",
  "results": [
    {"index": 0, "relevance_score": 0.98, "document": {"text": "Paris is ..."}},
    {"index": 7, "relevance_score": 0.41, "document": {"text": "..."}}
  ],
  "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": 2}}
}
```

---

## 6. Decision API — `POST /v1/systemone`

Jev（TypeSafe，`https://api.typesafe.ai/v1/systemone`）與 Clef 使用相同的 **SystemOne** 格式；可接入提供 SystemOne 相容 API 的後端，例如 llama.cpp。

### 6.1 Request

```json
{
  "model": "clef-flash",
  "state": "Checkout has been failing for every customer for the last hour.",
  "questions": {
    "urgent":   {"type": "noul",   "instructions": "Is this support request urgent?"},
    "team":     {"type": "choice", "instructions": "Which team should handle this request?",
                 "criteria": {"billing": "Payments", "technical": "Outages"}},
    "severity": {"type": "score",  "instructions": "How severe is the customer impact?",
                 "criteria": ["No impact", "Minor", "Major", "Critical"]}
  }
}
```

| 欄位 | 型別 | 說明 |
|------|------|------|
| `model` | string | 原樣轉送 |
| `state` | string \| object \| array | 要判斷的內容；一個 request 只有一個 state |
| `questions` | object | 題目名稱 → 題目定義，至少一題 |
| `questions.*.type` | `noul` \| `choice` \| `score` | `noul` 為是非題（回傳機率） |
| `questions.*.instructions` | string | 題目敘述 |
| `questions.*.criteria` | object \| array | `choice`：選項名稱 → 說明（≥ 2 個）；`score`：等級陣列（≥ 2 個）；`noul`：可選，只能有 `true` / `false` |

### 6.2 Response

```json
{
  "model": "clef-flash.gguf",
  "answers": {
    "urgent": {"type": "noul", "noul": 0.95},
    "team":   {"type": "choice", "choice": "technical", "confidence": 0.9, "probabilities": {"billing": 0.1, "technical": 0.9}}
  },
  "usage": {"input_tokens": 346, "output_tokens": 0}
}
```

### 6.3 分流規則

- 整個 request 送到**單一後端**，以加權輪流挑選，跳過 `disabled` / `unhealthy` 者。
- **不拆分**：所有 questions 共用同一個 state，同一份 state 只需 prefill 一次，拆開送反而變慢。
- Gateway **不解析也不驗證** body，request/response body、status code、`Content-Type` 原樣轉發（以串流方式搬移，不做 JSON 反序列化）；格式錯誤由後端回 `4xx`。

### 6.4 Decision as Reranker — `POST /decision/v2/rerank`

對外是 Cohere v2 rerank，後端是 decision 模型（pointwise）：每份 document 各送一個 `/v1/systemone`，問一個是非題，以「是」的機率當 `relevance_score`。Cohere SDK 把 base_url 設為 `http://<gateway>/decision` 即可使用。

- 設定：`services.decision_reranker`（§2）。沒有自己的後端，**共用 `services.decision` 的後端池**（權重、健康狀態、in-flight 統計、探測、fallback）；未設定時回 `404 {"message": "decision reranker is not configured"}`。可熱重載。
- Request：`query`（字串）、`documents`（字串，或含 `text` 的物件）、`top_n`（`0` 視同未指定）；非標準欄位 `instructions` 可覆寫題目。`model`、`return_documents`、`max_tokens_per_doc` 忽略。超過 `max_documents` 回 400。
- 每筆的 decision request：`{"state": <state_template 套入 query 與 document>, "questions": {"relevant": {"type": "noul", "instructions": ...}}}`，`model` 有設定才帶。`max_document_chars` 只截斷放進 state 的 document，回應中的 `document.text` 仍是原文。長文件可改設 `chunking`，依 §5.4 的規則切段（與 `max_document_chars` 只能擇一，兩者都設定時拒絕啟動 / reload），**每一段一個 decision 呼叫**，該 document 的分數取各段最高分；`max_documents` 仍以原始 document 數計算，`max_concurrency` 與分派則以段為單位。回應缺 `answers.relevant` 的 `noul` 答案視為無效回應（後端失敗）。
- 分派：每筆依權重平滑輪流交錯分給健康後端，同一 request 同時送出的呼叫數不超過 `max_concurrency`（不設則不限制）。單筆逾時沿用 decision 的 `request_timeout_ms`。
- 重試：與 `/v1/systemone` 不同，這些 request 由 gateway 產生且沒有副作用，所以依 §8.3 的冪等規則在 5xx / 逾時 / 無效回應時改送其他後端。
- 失敗：任一筆重試後仍失敗，整個 request 失敗（Cohere 錯誤格式，§8.5），不回傳部分結果。`use_fallback: true` 且 decision 有 fallback 時，**整個 request 的所有 document** 改送 fallback（Jev，分數尺度不同，不能與一般後端混排）；一般後端都不可用時也直接整包送 fallback。注意 fallback 每份 document 都是一次付費 API 呼叫。
- Response：

  ```json
  {"id": "<uuid>", "model": "<第一個 decision 回應的 model>",
   "results": [{"index": 2, "relevance_score": 0.79, "document": {"text": "..."}}],
   "usage": {"prompt_tokens": 4321}}
  ```

  依分數由高到低排序（同分時 index 小者在前），再套用 `top_n`。`usage.prompt_tokens` 為各筆（各段）`usage.input_tokens` 的總和（後端都沒回則省略）。access log 的 `items` 為 document 數，有切段時另記 `chunks`。
- 有切段時 fallback（Jev）也照樣切段，每一段都是一次付費呼叫。

### 6.5 Chat Completions — `POST /v1/chat/completions`

OpenAI 格式的 chat completions，可接 llama.cpp、vLLM 等 OpenAI 相容後端。設定為 `services.chat.groups`（§2），**選填**。

- **依 `model` 分組**：gateway 只讀出 request 的 `model` 欄位（其餘欄位不建立物件，base64 圖片也只是掃過），找到 `models` 含此名稱的群組，送到該組的後端池。每組有自己的後端、權重、健康狀態、統計與 tuning。
  - 沒有 `model`、不是字串、空字串或 body 不是 JSON → `400`（`invalid_request_error` / `bad_request`）
  - 沒有群組接受此 model（含未設定 chat）→ `404 {"error": {"message": "model \"x\" is not configured", "type": "invalid_request_error", "code": "model_not_found"}}`
- `model` 原樣轉送，gateway 不改寫，後端必須認得這個名稱；所以探測也用 `models` 的第一個。
- 分流、重試、fallback 與 decision（§6.3、§8.3、§8.6）相同：整個 request 以加權輪流送到該組的單一後端，status code、`Content-Type` 與 body 以串流原樣轉發，因此 `stream: true` 的 SSE 會逐段傳給 client。
- 只在連線建立失敗時改送同組的其他後端；後端回 5xx 原樣回傳（生成不保證冪等，串流也可能已開始）。
- `request_timeout_ms` 涵蓋到回應 body 傳完為止，長輸出或串流請設得夠長；逾時會在串流中途中斷連線。
- Gateway 自身錯誤（503、502、504）為 OpenAI 錯誤格式（§8.5）。
- 每組在 `status`、`/admin/backends`、metrics 的 `service` 標籤、reload 報告中名稱為 `chat/<組名>`。

---

## 7. 優雅重開（Graceful Reload / Restart）

需求：後端可能增加或減少；重開時正在跑的 request 要順利完成，之後的 request 用新後端分流。

### 7.1 熱重載（主要方式，不中斷服務）

用 CLI 觸發（見 §3.3）：

```bash
ai-gateway reload
```

- CLI 透過 `server.control_socket`（Unix domain socket）通知執行中的 gateway 重新載入，**等待結果**後印出差異並以 exit code 回報成功與否，可直接用在 script / systemd `ExecReload`。
- gateway 同時處理 `SIGHUP`（例如 `kill -HUP`），流程相同，但結果只寫進日誌。
- 不提供 HTTP 的 reload 端點。

流程：

1. 重新讀取並驗證 `config.yaml`；**驗證失敗則保留舊設定**，記錄錯誤，CLI 印出錯誤並以 exit code `1` 結束。
2. **並行探測**新設定中的所有後端（含沿用的舊後端），連不上的直接標記為 `disabled`（見 §8.2）。探測期間舊 pool 照常服務，總耗時上限約為 `probe.timeout_ms`。
3. 建立新的 `BackendPool`，以 `ArcSwap::store` 原子替換。
4. **進行中的 request**：在開始時已 `load()` 取得舊 pool 的 `Arc`，整個生命週期（含拆分、重試）都使用舊 pool，因此即使其後端在新設定中被移除，也會照常完成。
5. **新的 request**：一律使用新 pool。
6. 舊 pool 在最後一個參考它的 request 結束後自動釋放（`Arc` 計數歸零）。
7. 後端在新舊設定都存在時（以 URL 為鍵），沿用其統計數字；啟用狀態則以本次探測結果為準。
8. 監聽的 socket 不關閉，不會有連線被拒的空窗。

`ai-gateway reload` 輸出範例：

```
$ ai-gateway reload
reloaded config v3 from /etc/ai-gateway/config.yaml
embedding  + http://127.0.0.1:12353  disabled (connect refused)
reranker   - http://127.0.0.1:12362
decision   (no change)
```

加上 `--json` 時改輸出 JSON：

```json
{
  "version": 3,
  "changes": {
    "embedding": {"added": ["http://127.0.0.1:12353"], "removed": []},
    "reranker":  {"added": [], "removed": ["http://127.0.0.1:12362"]},
    "decision":  {"added": [], "removed": []}
  },
  "disabled": [
    {"service": "embedding", "url": "http://127.0.0.1:12353", "reason": "connect refused"}
  ]
}
```

> `server.listen`、`server.admin_listen`、`server.control_socket` 的變更無法熱重載，需走 §7.2 重啟流程（`reload` 會印出警告）。

### 7.2 優雅關閉（升級 binary 或更改監聽埠時）

新 process 啟動時同樣先探測所有後端（§8.2），連不上的後端一開始就是 `disabled`。

收到 `SIGTERM` / `SIGINT`，或執行 `ai-gateway shutdown`：

1. 進入 draining：`/healthz`、`/readyz` 回 `503`，讓上游 LB 停止送流量
2. 停止接受新連線（axum `with_graceful_shutdown`）
3. 等待所有 in-flight request 完成，最多 `shutdown_timeout_secs`；逾時則強制結束並記錄未完成數量
4. 結束 process

搭配 systemd 的 `Restart=always` 或外部 process manager 重新啟動。若要零空窗升級 binary：監聽 socket 設定 `SO_REUSEPORT`，先啟動新 process，再對舊 process 送 `SIGTERM`。

---

## 8. 後端選擇、健康檢查與錯誤處理

### 8.1 後端選擇
- **加權輪流**（smooth weighted round-robin），每個 service 各自一個原子計數器，不看負載。
  - 依各後端的 `weight` 比例分派，例如 `1` / `3` 即每 4 個 request 中 1 個與 3 個；分佈是平滑交錯的，不會先連續打同一台
  - 拆分（embedding / rerank）時，各份筆數也依 `weight` 比例切分；權重相同即平分
- 拆分時的 H（健康後端數）只計算**啟用中且健康**的後端。
- `disabled` 的後端一律不選。
- 啟用中的後端若全部 `unhealthy`，仍嘗試全部（避免因誤判而完全停擺）；設有 fallback 時改送 fallback（§8.6）。
- **輸入上限**（`max_input_chars`）：request 的輸入字元數超過某後端的上限時，該後端（含 fallback）對這個 request 視同不存在，挑選、重試、改送 fallback 都跳過它。
  - 字元數 = request JSON 中所有**字串值**（不含 key）的 Unicode 字元數總和；不做 tokenize。多數 tokenizer 下一個 token 至少約一個字元（中文約 1–1.5 字元、英文約 4 字元），因此字元數大致是 token 數的上界。例如 context window 8192 tokens、內容可能是中文時，建議設 7000 左右，保留後端 prompt 樣板、chat template 與輸出的空間；內容以英文為主時此值偏保守。
  - `/v1/systemone`、`/v1/chat/completions` 以整個 request body 計算（`model`、`role` 等字串也計入；多題 decision 會計入所有題目；chat 的 base64 圖片也會計入）。`/decision/v2/rerank` 以每一段 decision 呼叫（state + 題目）各自計算：輪到的後端放不下該段時，順著輪流順序改給下一個放得下的後端；有任何一段沒有一般後端放得下時，整個 request 改送 fallback（需放得下最長的一段、且 `use_fallback`）。
  - 有後端可用、但都放不下 → 回 `400`（`input too long: N characters exceeds max_input_chars of every available backend`），不送出。
  - service 內沒有任何後端設定上限時，不解析 request body，行為與未支援此功能時相同。
- 某 service 的後端全部 `disabled` → 該 service 的 request 直接回 `503`（`no available backend`），`/readyz` 回 `503`。

### 8.2 後端狀態與健康檢查

每個後端有三種狀態：

| 狀態 | 意義 | 會被選中？ |
|------|------|-----------|
| `enabled` | 正常 | 是 |
| `unhealthy` | 執行期間暫時失敗，冷卻中 | 否（全部不健康時例外，見 §8.1） |
| `disabled` | 啟動 / reload 時連不上 | 否 |

**啟動 / reload 時的探測**

不假設後端的實作（不依賴 `/health` 之類的專屬端點），而是對每個後端**實際打一次該服務的 API**，並行進行：

| Service | 探測請求 |
|---------|----------|
| embedding | `POST /v1/embeddings` `{"input": "ping"}` |
| reranker | `POST /v2/rerank` `{"query": "ping", "documents": ["ping"]}` |
| decision | `POST /v1/systemone` `{"state": "ping", "questions": {"probe": {"type": "noul", "instructions": "Is this a test?"}}}` |
| chat | `POST /v1/chat/completions` `{"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}` |

- 若該 service 設定了 `probe_model`，請求中加上 `"model": <probe_model>`；chat 群組固定帶 `models` 的第一個
- 在 `probe.timeout_ms` 內回 `2xx`，且回應是可解析的 JSON（embedding 含 `data`、reranker 含 `results`、decision 含 `answers`、chat 含 `choices`）→ 通過
- 其餘情況（連不上、逾時、非 `2xx`、回應格式不符）→ 標記為 `disabled`，記錄 `WARN` 日誌與原因（例如 `connect refused`、`timeout`、`HTTP 503`、`invalid response`）
- 這樣可以抓到「port 開著但模型還沒載入好」或「這個 port 跑的不是這種服務」的情況
- 有後端被停用**不會**讓啟動或 reload 失敗；即使某 service 全部停用，gateway 仍會啟動（記錄 `ERROR` 日誌，該 service 回 `503`）

**停用後端不會自動恢復**
- `disabled` 的後端在本次設定生效期間一律不使用（除非以 `ai-gateway enable` 強制啟用），gateway 不會在背景重新探測
- 後端修好後，執行 `ai-gateway reload` 才會重新探測，通過即加回分流
- 可先用 `ai-gateway check` 確認後端已能通過探測，再執行 `reload`

**執行期間的被動健康檢查**
- 連線失敗、逾時或回 `5xx` 算一次失敗；**連續**失敗 `unhealthy_threshold` 次 → 該後端標記為 `unhealthy` `unhealthy_cooldown_secs` 秒
- 例外：逾時時若同一後端在這段等待期間仍有其他 request 成功完成，視為**過載排隊**而非失效，只計入 `errors`、照常改送其他後端，但不累積連續失敗次數；等待期間完全沒有成功回應才算一次失敗
- 成功一次即將連續失敗次數歸零
- 冷卻結束後自動恢復可被選中；若下一次仍失敗，立即再次標記為 `unhealthy`（不必再累積到門檻）

### 8.3 重試
- Embedding 與 Rerank 為冪等運算：子請求失敗（連線錯誤、逾時、`5xx`）時，改送**其他**健康後端，最多 `max_retries` 次
- Decision 與 Chat：只在**連線建立失敗**（request 尚未送出）時重試，避免非冪等操作重複執行
- 後端回 `4xx` 不重試，直接把該錯誤回傳給 client

### 8.4 拆分請求的失敗語意
- 任一子請求在重試後仍失敗 → **整個 request 失敗**，不回傳部分結果
- 若子請求回 `4xx`，原樣回傳第一個 `4xx`（例如 input 過長）
- 其餘情況回 `502`（後端錯誤）或 `504`（逾時）

### 8.5 錯誤格式
- Embedding 與 Chat 依 OpenAI 格式：

  ```json
  {"error": {"message": "all backends failed", "type": "upstream_error", "code": "bad_gateway"}}
  ```

- Rerank 依 Cohere 格式：`{"message": "all backends failed"}`
- Decision：後端錯誤原樣傳遞；gateway 自身錯誤回 `{"error": "..."}`

### 8.6 Fallback

`services.<service>.fallback` 指定一個「最後手段」後端，只在一般後端都失效時使用。`fallback-fastapi/server.py` 同時提供三種：embedding 用 CPU 跑 voyage-4-nano；reranker 轉送 Cohere `rerank-v4.0-fast`；decision 轉送 Jev `jev-1.14.0`。

- 不參與加權輪流與拆分。
- 一般後端全部 `disabled` 或全部 `unhealthy` 時，整個 request 直接送 fallback（不拆分），不再嘗試不健康的一般後端（取代 §8.1「全部不健康仍嘗試全部」）。
- Embedding：子請求在一般後端依 §8.3 重試後仍失敗時，**只有該份**改送 fallback 一次（不計入 `max_retries`）。同一模型的向量可以混用。
- Reranker：fallback 是不同模型，分數尺度不同，不能和一般後端的分數混排。因此拆分後任一份重試失敗時，**整個原始 request** 改送 fallback，回應原樣傳回（不合併）。
- Decision：依 §8.3 只在連線建立失敗時重試；一般後端都連不上時改送 fallback。後端回 5xx 仍原樣傳回，不改送（不保證冪等）。
- 4xx 不會觸發 fallback。
- 啟動 / reload 時也會探測 fallback；探測失敗則停用，行為與沒有 fallback 相同。reranker / decision 的探測會實際呼叫 Cohere / Jev 各一次。執行期間 fallback 標記為 `unhealthy` 時仍會使用。
- `request_timeout_ms` 可單獨覆寫（CPU 推論較慢）。
- fallback 可用時，`/readyz` 視該 service 為可用；`status` 與 `/admin/backends` 以 `fallback` 標示。

---

## 9. 其他

- **驗證**：gateway 不做 API key 驗證，任何能連到 `server.listen` 的 client 都可使用；client 帶的 `Authorization` header 原樣轉送後端。
- **Header**：每個回應加上 `x-request-id`（沿用 client 帶入的值或自動產生），並轉送給後端以便追蹤。
- **Body 大小上限**：預設 32 MB，可設定。
- **可觀測性**：`/metrics`（Prometheus 格式，管理埠）— 各 service/backend 的請求數、處理筆數（`ai_gateway_backend_items_total`，僅 embedding / reranker）、錯誤數、延遲分佈、in-flight 數。
- **效能目標**：gateway 自身額外延遲 p99 < 1 ms（不含後端時間）；JSON 合併時只解析需要改寫的欄位（`index`、`usage`），`embedding` 向量以 `serde_json::value::RawValue` 原樣搬移，不做浮點數重新解析與序列化。

### 9.1 Access log

每個 request（`/healthz`、`/readyz` 除外）在回應 body 傳完（或 client 中斷連線）時寫一行 `INFO` 日誌，`target` 為 `access`、`message` 為 `request`，欄位：

| 欄位 | 說明 |
|------|------|
| `request_id` | `x-request-id`（client 帶的或 gateway 產生的） |
| `client` | client IP |
| `method`、`path`、`status` | 回給 client 的狀態碼 |
| `service` | 端點所屬 service：`embedding`、`reranker`、`decision`（含 `/decision/v2/rerank`）、`chat`；其他路徑無此欄位 |
| `group` | chat 的群組名稱；`model` 找不到群組（400、404）時無此欄位 |
| `duration_ms` | gateway 收到 request 到送出回應 header 的時間；decision / chat 以串流回傳，不含 body 傳輸 |
| `total_ms` | gateway 收到 request 到回應 body 傳完的時間（chat SSE 串流時涵蓋整段生成） |
| `items` | embedding 的 input 筆數、rerank 的 documents 筆數；decision 沒有此欄位 |
| `chunks` | rerank 有 document 被切段時（§5.4），實際送出算分的段數；沒有切段則無此欄位 |
| `backends` | 依序列出每次後端呼叫與結果，例如 `http://a:1 500, http://b:1 200`；結果為狀態碼或錯誤原因（`timeout`、`connect failed: ...`、`invalid response: ...`）。沒呼叫後端（例如 400、503）時為空字串 |
| `fallback` | 是否呼叫過 fallback 後端 |
| `usage` | 後端回應中的 `usage` 物件，原樣記錄成 JSON 字串（欄位依後端而定，例如 embedding / rerank 的 `prompt_tokens`、`total_tokens`，decision 的 `input_tokens`、`output_tokens`，chat 的 `prompt_tokens`、`completion_tokens`）。多次成功的後端呼叫（拆分、切段、decision as reranker）時把數值欄位加總。只計 2xx 回應；後端沒回 `usage`（例如 Cohere fallback、chat 串流但 client 沒帶 `stream_options.include_usage`）時無此欄位 |

範例：

```json
{"timestamp":"2026-01-01T00:00:00Z","level":"INFO","fields":{"message":"request","request_id":"f9fb90d9-...","client":"192.0.2.10","method":"POST","path":"/v1/embeddings","status":200,"duration_ms":1.02,"items":1,"backends":"http://127.0.0.1:12352 500, http://127.0.0.1:12351 500, http://127.0.0.1:12359 200","fallback":true,"total_ms":1.05,"usage":"{\"prompt_tokens\":16,\"total_tokens\":16}"},"target":"access"}
```

不想要 access log 時可設 `RUST_LOG=info,access=off`。

日誌檔（`--log-dir`，預設 `logs/`）依 service 分開：access log 寫到 `ai-gateway-<service>.log.YYYY-MM-DD`，chat 每個群組寫到 `ai-gateway-chat-<組名>.log.YYYY-MM-DD`（第一次有 request 時才建立，reload 新增的群組也適用），沒有 `service` 或沒有 `group` 的 access log 與其他日誌寫到 `ai-gateway.log.YYYY-MM-DD`。stdout 仍輸出全部日誌。

