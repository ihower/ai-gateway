# ai-gateway

[ihower](https://ihower.tw) 的地端 AI 推論工具箱：整合 embedding、reranking 與 decision 服務，包含 Rust API gateway、NVIDIA CUDA / AMD ROCm / Vulkan 推論後端，以及以 Python FastAPI 實作的 fallback 服務。

當地端 GPU 後端不可用時，fallback 提供以下替代方案：

- **Embedding**：模型體積小，可暫時用 CPU 推論維持服務，但吞吐量較低。
- **Reranker**：改用 Cohere API。分數尺度與地端模型不同，不宜沿用相同門檻，但仍可用於相關性排序。
- **Decision**：改用 Jev API，維持相同的 SystemOne 請求與回應格式。

## Gateway 功能

以 Rust 實作的 API gateway，前置 embedding（OpenAI 格式）、reranker（Cohere 格式）、decision（Jev / SystemOne 格式）與選填的 chat（OpenAI chat completions 格式）四類後端。完整規格見 [SPEC.md](SPEC.md)。

- Embedding / reranker：多筆 input / documents 平分到各後端並行處理，再合併回應
- Rerank 長文件切段：超過設定字元數的 document 切成重疊的多段分別算分，取最高分（`/v2/rerank` 與 `/decision/v2/rerank` 都支援）
- Decision / chat：整個 request 輪流分派到單一後端，chat 支援 `stream: true` 串流轉發，並依 request 的 `model` 分到不同群組的後端
- 啟動與 reload 時實際打一次各後端 API，連不上的後端停用到下次 reload
- `ai-gateway reload` 熱重載後端清單，進行中的 request 用舊清單完成

## 後端專案

GPU 後端放在 `backends/`，Python FastAPI fallback 放在根目錄的 `fallback-fastapi/`，由此 Git repo 統一管理：

| 子目錄 | 用途 |
|--------|------|
| [fallback-fastapi](#fallback) | CPU embedding 與 Cohere / Jev fallback |
| [voyage-4-nano-cuda](backends/voyage-4-nano-cuda/README.md) | NVIDIA CUDA embedding |
| [voyage-4-nano-rocm](backends/voyage-4-nano-rocm/README.md) | AMD ROCm embedding |
| [llama-nemotron-rerank-1b-v2-cuda](backends/llama-nemotron-rerank-1b-v2-cuda/README.md) | NVIDIA CUDA reranker |
| [llama-nemotron-rerank-1b-v2-rocm](backends/llama-nemotron-rerank-1b-v2-rocm/README.md) | AMD ROCm reranker |
| [pplx-decider-flash-cuda](backends/pplx-decider-flash-cuda/README.md) | NVIDIA CUDA decision：vLLM 跑 pplx-decider-flash-v1.3（NVFP4），`start_nvfp4.sh` 啟動 |
| [pplx-decider-flash-rocm](backends/pplx-decider-flash-rocm/start.sh) | AMD ROCm decision：Docker vLLM ROCm 映像跑 pplx-decider-flash-v1.3（線上 FP8），沿用 CUDA 版的 middleware |
| [vllm-d3-nano-cuda](backends/vllm-d3-nano-cuda/start.sh) | NVIDIA CUDA decision：`llama serve` 跑 vllm-d3-nano（Q8_0 GGUF） |
| [vllm-d3-nano-rocm](backends/vllm-d3-nano-rocm/start.sh) | AMD ROCm decision：Docker llama.cpp `server-rocm` 映像跑 vllm-d3-nano（Q8_0 GGUF） |
| [vllm-d3-nano-vulkan](backends/vllm-d3-nano-vulkan/start.sh) | Vulkan decision：distrobox 容器內 `llama-server` 跑 vllm-d3-nano（Q8_0 GGUF） |

Decision 後端都提供 SystemOne 格式的 `POST /v1/systemone`，可在 `services.decision` 混用。只有 `start.sh` 的子目錄沒有獨立 README，用法與可覆寫的環境變數寫在腳本開頭的註解。

各 Python 後端保留獨立的 `pyproject.toml`、`uv.lock` 與 `.venv`，Python、vLLM 和 GPU 套件版本不可混用。請先進入對應子目錄，再依其 README 安裝與啟動；gateway 的建置方式不變。模型快取與原 repo 的虛擬環境不隨整併搬移。


## 建置

```bash
./build.sh    # cargo build --release，並複製到根目錄的 ./ai-gateway
```

根目錄隨 Git 提供的 `ai-gateway` binary 適用於 **Linux x86-64（Intel / AMD 64 位元），需要 glibc ≥ 2.34**，採動態連結。符合條件的部署端 `git pull` 後即可直接執行，不需要安裝 Rust；gateway 本身不需要 CUDA 或 ROCm，GPU 執行環境由各推論後端負責。

此 binary 無法直接在 macOS、Windows、Linux ARM64 或使用 musl 的 Alpine Linux 執行。其他平台需另行確認原始碼與依賴的相容性並自行建置。

修改 Rust 程式碼後，commit 前請先執行 `./build.sh`，讓 binary 與程式碼一致。

## 使用

```bash
# 首次使用：複製範例並依部署環境修改；config.yaml 已被 Git 忽略
cp config.yaml.example config.yaml

# 啟動（預設讀 ./config.yaml，可用 --config 或 AI_GATEWAY_CONFIG 指定）
./ai-gateway serve

# 修改 config.yaml 後熱重載，印出後端增減與被停用的後端
./ai-gateway reload

# reload 前先檢查設定檔並探測後端，不影響執行中的 gateway
./ai-gateway check

# 查看目前各後端狀態
./ai-gateway status

# 將各後端的 requests / items / errors / 延遲統計歸零（統計只存在記憶體，重啟也會歸零）
./ai-gateway reset

# 優雅關閉：停止接受新連線，等進行中的 request 完成後結束（等同送 SIGTERM）
./ai-gateway shutdown

# 手動停用後端：用 status 顯示的編號，或 name / url（加 --service 只套用到單一 service）
./ai-gateway disable 3
./ai-gateway disable gpu-1
./ai-gateway disable http://10.0.0.5:8001 --service embedding

# 強制啟用後端（例如 reload 探測時後端排隊太久沒回應而被誤判失效），指定方式同 disable
./ai-gateway enable 3
```

手動停用的後端不再接新的 request（進行中的照常完成），`status` 顯示 `disabled (disabled manually)`。要恢復時執行 `./ai-gateway enable`，或 `./ai-gateway reload`（reload 會重新探測所有後端，探測通過就恢復）。

`enable` 會強制啟用後端：解除手動停用、忽略 reload / 啟動時的探測失敗，並清除 unhealthy 狀態。適用於後端其實活著、只是探測當下排隊太多沒回應的情況。效果只持續到下次 reload：屆時重新探測，若仍失敗會再次停用。

`reload` / `status` / `reset` / `shutdown` / `disable` / `enable` 的 exit code：`0` 成功；`1` 設定錯誤或 reload 失敗（舊設定保留）；`2` 連不到執行中的 gateway。

升級 binary 或修改監聽位址時，執行 `./ai-gateway shutdown` 或送 `SIGTERM`：gateway 停止接受新連線，等進行中的 request 完成（最多 `shutdown_timeout_secs`）後結束。

## Fallback

各 service 的後端都失效時，gateway 會改送該 service 的 `fallback`（見 SPEC §8.6）。Fallback 是獨立的 Python process（`fallback-fastapi/server.py`），三種 service 共用：

| Service | Fallback |
|---------|----------|
| embedding | CPU 上以 Sentence Transformers 跑 `voyageai/voyage-4-nano`；回應格式、prompt（`input_type`）、`dimensions` 與 `usage` 都與 vLLM 後端一致 |
| reranker | 轉送 Cohere `rerank-v4.0-fast`；回應改成 vLLM 的形狀（帶 `document.text`），沒有 `usage`，分數尺度與 nemotron 不同 |
| decision | 轉送 Jev `jev-1.14.0`（SystemOne 格式），回應原樣傳回 |

API key 放在 `fallback-fastapi/.env`（`COHERE_API_KEY`、`JEV_API_KEY`），以 override 方式載入；client 帶的 `Authorization` 不會轉送給雲端 API。

```bash
cd fallback-fastapi
cp -n .env.example .env       # 首次設定：填入需要的 API key；不覆蓋既有 .env
uv run server.py              # 預設 127.0.0.1:12359；FALLBACK_DTYPE=fp32 可改用 float32
uv run pytest -q              # 對照 vLLM 後端驗證，並實際呼叫 Cohere / Jev 少量請求
```

Gateway 啟動或 reload 時，fallback 必須已在執行，否則探測失敗會被停用，要等下次 `reload` 才會重新探測。

## 日誌

Gateway 以 JSON 格式輸出全部日誌到 stdout，同時寫到 `logs/` 下的檔案（依 UTC 日期每日切檔，每種檔預設保留 30 個，超過時刪除最舊的；相對路徑以啟動時的工作目錄為基準）：

| 檔案 | 內容 |
|------|------|
| `ai-gateway-embedding.log.YYYY-MM-DD` | `/v1/embeddings` 的 access log |
| `ai-gateway-reranker.log.YYYY-MM-DD` | `/v2/rerank` 的 access log |
| `ai-gateway-decision.log.YYYY-MM-DD` | `/v1/systemone`、`/decision/v2/rerank` 的 access log |
| `ai-gateway-chat-<組名>.log.YYYY-MM-DD` | `/v1/chat/completions` 的 access log，每個 chat 群組一個檔 |
| `ai-gateway.log.YYYY-MM-DD` | 其餘日誌：啟動、reload、重試 / fallback 警告、錯誤，以及其他路徑（例如 404）的 access log |

每個 request 會寫一行 access log（`"target":"access"`），包含狀態碼、耗時、呼叫過的後端與結果、是否用到 fallback，以及後端回報的 `usage`（token 數），欄位見 SPEC §9.1。

```bash
./ai-gateway serve | jq -c 'select(.target == "access") | .fields'   # 只看 access log
RUST_LOG=info,access=off ./ai-gateway serve              # 關閉 access log（stdout 與檔案都會關）
./ai-gateway serve --log-dir /var/log/ai-gateway --log-keep 14   # 改目錄與保留數（或 AI_GATEWAY_LOG_DIR / AI_GATEWAY_LOG_KEEP）
./ai-gateway serve --no-log-file                         # 只輸出到 stdout
tail -f logs/ai-gateway-reranker.log.$(date -u +%F) | jq -c .fields
```

## 端點

| Method | Path | 說明 |
|--------|------|------|
| POST | `/v1/embeddings` | OpenAI 格式 embedding |
| POST | `/v2/rerank` | Cohere v2 格式 rerank |
| POST | `/v1/systemone` | Decision（Jev / SystemOne 格式） |
| POST | `/v1/chat/completions` | OpenAI 格式 chat completions，依 `model` 送到 `services.chat.groups` 中對應的群組（選填） |
| GET | `/healthz`、`/readyz` | 健康檢查 |
| GET | `/healthcheck/{service}` | 單一 service 健康檢查，任一一般後端（不含 fallback）可用即 `200`；chat 群組為 `chat/<組名>`，`chat` 則每一組都要正常 |
| GET | `/admin/backends`、`/admin/config`、`/metrics` | 管理埠（唯讀） |

## 部署

建議將 **app、`ai-gateway` 與 Python FastAPI fallback 部署在同一台機器**，透過 localhost 溝通。Gateway 與 fallback 的服務層都很輕量，不需要顯卡；embedding fallback 會載入模型並使用 CPU 推論，仍需預留記憶體與 CPU 資源。

需要 NVIDIA CUDA / AMD ROCm / Vulkan 的推論後端則部署到其他 GPU 機器，由 gateway 經網路呼叫。這樣 GPU 後端不可用時，app 所在機器仍可透過 CPU embedding 或雲端 API fallback 維持服務。

詳細部署步驟（systemd、設定檔放置、更新流程）見 [docs/deploy.md](docs/deploy.md)。

## 測試

```bash
cargo test
```

## 授權

本專案採用 [MIT License](LICENSE)。Copyright (c) 2026 Wen-Tien Chang (ihower)。

第三方套件、模型權重與雲端 API 仍適用各自的授權及使用條款，不包含在本專案的 MIT 授權範圍內。
