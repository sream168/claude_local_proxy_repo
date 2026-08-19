# Claude / OpenAI / Codex Local Proxy

这是一个同时服务 Claude Code、Codex CLI 和普通 OpenAI 兼容客户端的本地异步代理。核心用途是让只提供 `/v1/chat/completions` 的第三方上游，也能作为 Codex CLI 的 Responses API provider 使用，同时保留原有 Anthropic Messages、batch、count_tokens 和原始流代理能力。

生产逻辑集中在 `proxy.py`，不要求上游模型真的来自 OpenAI。Codex 看到的 `gpt-5.5`、`gpt-5.4` 可以通过 `model_map.openai` 映射到任何兼容 Chat Completions 的模型。

## 协议流

```text
Codex CLI
  POST /openai/v1/responses (Responses JSON / typed SSE)
          │
          ▼
proxy.py：鉴权、限流、模型/effort/工具转换、错误归一化
          │
          ▼
第三方上游
  POST /v1/chat/completions (Chat Completions JSON / SSE)

返回方向：Chat completion / chunks → Responses object / typed events → Codex CLI

Claude Code → /v1/messages → proxy.py → Anthropic /v1/messages → 原格式返回
```

## 主要能力

- `/v1/responses`、`/openai/responses`、`/openai/v1/responses` 转换到上游 `/v1/chat/completions`。
- 非流式 Responses object 和流式 typed SSE 双向适配。
- Responses function、custom tool、client tool-search 的定义、调用和历史输出转换。
- `xhigh`、`high` 等 reasoning effort 的映射或删除。
- 六个可选 Chat 字段的精确、单次兼容重试。
- `/v1/chat/completions` 三种入口原始 SSE 直通。
- Anthropic Messages、message batches、batch results、files content、count_tokens 和 SSE 保持可用。
- 本地鉴权、模型映射、请求体上限、连接池、拆分超时、TLS/出站代理配置。
- 有界上游错误读取、请求级敏感信息脱敏、安全健康页和结构化日志。

## 安装与启动

Windows 可以直接运行：

```powershell
.\run.ps1
```

或：

```bat
run.bat
```

通用方式：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp config.example.yaml config.yaml # 已有本地配置时不要覆盖
python proxy.py
```

默认从同目录 `config.yaml` 读取配置；可通过 `PROXY_CONFIG=/path/to/config.yaml` 指定其他文件。

## Codex CLI 配置

推荐把 provider base URL 明确写到 `/openai/v1`，避免根 `/v1/models` 的 Anthropic/OpenAI 路由歧义：

```toml
model = "gpt-5.5"
model_provider = "local-chat-proxy"
model_reasoning_effort = "xhigh"

[model_providers.local-chat-proxy]
name = "Local Chat Completions Proxy"
base_url = "http://127.0.0.1:4000/openai/v1"
env_key = "OPENAI_API_KEY"
wire_api = "responses"
```

把 `OPENAI_API_KEY` 设置为本地代理 key，而不是第三方上游 key：

```bash
export OPENAI_API_KEY=local-dev-token
```

两层凭据互相独立：

- `OPENAI_API_KEY` / Codex 请求头：访问本地代理，对应 `local_auth.api_keys`。
- `upstreams.openai.api_key`：本地代理访问第三方上游。为空时才透传客户端凭据。

### 推荐的 `config.yaml` 骨架

先用 identity 映射验证 Codex 链路，确认 `/v1/responses`、`xhigh`、流式和工具调用都通了，再把右侧替换成任意兼容 `/v1/chat/completions` 的真实模型名。

```yaml
listen_host: 127.0.0.1
listen_port: 4000
timeout_seconds: 600
max_request_body_bytes: 33554432
allow_insecure_upstream_tls: false

http_client:
  connect_timeout_seconds: 10
  read_timeout_seconds: null
  write_timeout_seconds: 60
  pool_timeout_seconds: 10
  max_connections: 100
  max_keepalive_connections: 20
  keepalive_expiry_seconds: 30

upstreams:
  openai:
    base_url: https://third-party.example.com/openai/v1
    api_key: ""
  anthropic:
    base_url: https://third-party.example.com/anthropic/v1
    api_key: ""

local_auth:
  enabled: true
  api_keys:
    - local-dev-token
  accept_bearer: true
  accept_x_api_key: true

model_map:
  openai:
    gpt-5.5: gpt-5.5
    gpt-5.4: gpt-5.4
  anthropic: {}

compat:
  openai:
    responses_to_chat:
      enabled: true
      chat_completions_path: chat/completions
      reasoning_effort_map:
        xhigh: xhigh
        high: high
      retry_without_unsupported_optional_fields: true
      send_stream_options: false
      pass_store: false
      pass_prompt_cache_key: false
```

你后面上线时，可以把右侧映射替换成任何兼容 `/v1/chat/completions` 的模型，例如：

```yaml
model_map:
  openai:
    gpt-5.5: vendor/code-pro-model
    gpt-5.4: vendor/code-fast-model
```

Responses 返回给 Codex 的 `model` 仍使用客户端别名，上游只看到映射后的名称。

### curl 验证

非流式：

```bash
curl -sS http://127.0.0.1:4000/openai/v1/responses \
  -H 'Authorization: Bearer local-dev-token' \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-5.5","input":"Return exactly OK","stream":false}'
```

流式：

```bash
curl -N http://127.0.0.1:4000/openai/v1/responses \
  -H 'Authorization: Bearer local-dev-token' \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-5.5","input":"Return exactly OK","stream":true,"reasoning":{"effort":"xhigh"}}'
```

正常流会依次出现 `response.created`、输出 delta/done、`response.output_item.done` 和 `response.completed`（或 `response.incomplete`）。

## Responses → Chat 兼容设置

```yaml
compat:
  openai:
    responses_to_chat:
      enabled: true
      chat_completions_path: chat/completions
      reasoning_effort_map:
        xhigh: xhigh
        high: high
      retry_without_unsupported_optional_fields: true
      send_stream_options: false
      pass_store: false
      pass_prompt_cache_key: false
```

规则：

- `reasoning_effort_map` 可以映射到另一个 effort；值为 `null` 时不向上游发送该字段，例如 `xhigh: null`。
- `verbosity`、`reasoning_effort`、`parallel_tool_calls`、`stream_options`、`store`、`prompt_cache_key` 只有在上游 400/422 精确指出不支持对应字段时，才删除该字段重试一次。
- 401/403/429/5xx、超时、流中断、模糊错误文字不会自动重试，避免重复生成和计费。
- `send_stream_options=true` 会为流请求发送 `{include_usage:true}`；默认关闭以兼容旧上游。
- `pass_store` 和 `pass_prompt_cache_key` 默认关闭；开启后才透传相应请求字段。
- `enabled=false` 表示不做 Responses↔Chat 转换，而把 `/responses` 直接代理到 OpenAI 上游的 `/v1/responses`。

## 工具兼容范围

已支持：

- function tools 和 `tool_choice`。
- Codex custom tools；在 Chat 上游使用 `{input:string}` wrapper，响应时还原原始 input。
- client tool-search；通过保留函数名桥接，并还原为 `tool_search_call` / `tool_search_output`。
- 并行、交错工具调用和文本+工具混合输出。

明确限制：

- hosted tools 在 `tool_choice=auto` 时按 best effort 删除；若被强制选择，或 `required` 删除后没有可执行工具，则返回 400。
- `previous_response_id`、`conversation` 等服务端有状态续写无法用无状态 Chat 上游表示，会返回 400。
- file-ID-only 图片无法转换；带 URL/data URL 的 `input_image` 可以转换。
- `background=true` 不支持。
- Responses WebSocket、compact、cancel、input_items 等子操作不代理，返回 501/405，而不是伪造结果。
- 上游若不给 usage，最终 Responses usage 使用零值兼容结构。

## 路由

| 本地入口 | 上游协议 | 说明 |
|---|---|---|
| `/openai/v1/responses` | OpenAI | Codex 推荐；默认转换到 Chat Completions |
| `/v1/responses` | OpenAI | 兼容入口 |
| `/openai/v1/chat/completions` | OpenAI | JSON/SSE 原始 Chat 代理 |
| `/v1/chat/completions` | OpenAI | 明确的根 Chat 入口 |
| `/openai/v1/models` | OpenAI | OpenAI/Codex 模型发现 |
| `/v1/messages` | Anthropic | Claude Code 推荐 |
| `/anthropic/messages` | Anthropic | 显式 Anthropic 前缀 |
| `/v1/messages/batches` | Anthropic | message batches |
| `/v1/messages/count_tokens` | Anthropic | 严格条件下本地估算 fallback |

普通根 `/v1/models` 保持 Anthropic 行为；只有带 `client_version`、`originator: codex_exec` 或 Codex User-Agent 时才按 OpenAI 请求处理。Codex 标记请求若上游返回标准 OpenAI `{object:"list",data:[...]}`，代理会故意返回最小、已验证的 `{"models":[]}`；显式配置的 Codex model 仍可使用，但不会把未验证的 OpenAI list item 冒充 Codex 元数据。上游已经返回顶层 `models` 数组时则保留。

所有 base URL 与路径会规范拼接：base 已以 `/v1` 结束时不会产生 `/v1/v1/...`。

## Claude Code 配置

Claude Code 继续使用 Anthropic Messages：

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:4000",
    "ANTHROPIC_AUTH_TOKEN": "local-dev-token",
    "NO_PROXY": "localhost,127.0.0.1,::1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"
  }
}
```

- `/v1/messages` 和 `/anthropic/messages` 都会进入 Anthropic 上游的单一 `/v1/messages`。
- batch 子请求中的 model 同样会映射。
- batch results、文件内容和 Messages SSE 使用背压式原始流，不缓存完整响应。
- `count_tokens_fallback=true` 只对 404/405/501、连接失败和连接超时做本地估算；认证、限流、服务端错误和读取超时不会被估算值掩盖。

## 生产配置建议

建议从 `config.example.yaml` 复制，并重点检查：

- 保持 `listen_host: 127.0.0.1`；若需要远程访问，放在带 TLS/访问控制的反向代理后。
- 保持 `local_auth.enabled: true`，使用随机、足够长的 key。
- 长期运行设置 `allow_insecure_upstream_tls: false`。设为 true 时启动会输出 `tls_verification_disabled` 告警。
- `max_request_body_bytes` 同时约束 Content-Length 和实际分块读取，默认 32 MiB。
- `http_client` 分别控制 connect/read/write/pool timeout 和连接池；`read_timeout_seconds: null` 会沿用 `timeout_seconds`。
- 非 2xx Chat 错误正文最多读取 64 KiB+1 字节；日志和错误会脱敏凭据、URL 私密部分与请求内容。
- hop-by-hop headers、动态 `Connection` headers、无效 Content-Length 都会被拒绝或过滤。
- 流式响应遵循背压；正常结束、异常和客户端取消都幂等关闭上游连接。

示例资源设置：

```yaml
max_request_body_bytes: 33554432
http_client:
  connect_timeout_seconds: 10
  read_timeout_seconds: null
  write_timeout_seconds: 60
  pool_timeout_seconds: 10
  max_connections: 100
  max_keepalive_connections: 20
  keepalive_expiry_seconds: 30
```

### 出站代理

```yaml
outbound_proxy:
  enabled: true
  url: http://127.0.0.1:7890
  openai_url: ""
  anthropic_url: ""
  trust_env: false
```

只支持 HTTP/HTTPS proxy scheme。`openai_url`、`anthropic_url` 可分协议覆盖；为空时回退到全局 `url`。

## 健康检查和日志

`GET /healthz` 不返回上游/代理 URL、监听地址或任何凭据。示例：

```json
{
  "ok": true,
  "adapter_enabled": true,
  "verify_upstream_tls": true,
  "outbound_proxy": {
    "enabled": false,
    "openai_enabled": false,
    "anthropic_enabled": false,
    "trust_env": false
  },
  "limits": {
    "max_request_body_bytes": 33554432,
    "connect_timeout_seconds": 10,
    "read_timeout_seconds": 600.0,
    "write_timeout_seconds": 60,
    "pool_timeout_seconds": 10,
    "max_connections": 100,
    "max_keepalive_connections": 20,
    "keepalive_expiry_seconds": 30
  }
}
```

请求日志包含安全 `request_id`、method、local route、protocol、status、outcome、exception category 和 `elapsed_ms`，不记录 body、Authorization、X-Api-Key 或完整 URL。流式日志只在流真实完成、失败或取消后输出。

## 常见问题

### Codex 请求到了代理但上游 404

检查 `upstreams.openai.base_url` 与 `chat_completions_path`。推荐 base 以 `/v1` 结束，path 使用相对值 `chat/completions`。代理会自动避免重复 `/v1`。

### 上游不接受 xhigh 或 verbosity

先在 `reasoning_effort_map` 映射或删除 effort。保持精确兼容重试开启可处理明确的 400/422 unsupported-parameter 错误，但不会对任意错误盲目重试。

### Claude Code count_tokens 返回错误

401/403/429/5xx 和 ReadTimeout 现在会保留，不再用估算值掩盖。确认本地 key、Anthropic 上游 key、网络和限流状态。

### 证书问题

只在排障期间临时设置 `allow_insecure_upstream_tls: true`。链路跑通后恢复 false 并修复上游证书链。
