# Codex Responses 到 Chat Completions 适配器设计

日期：2026-08-19

## 1. 背景

本项目当前提供 OpenAI 兼容接口和 Anthropic Messages 接口的本地代理能力。最新需求是让只提供 `/v1/chat/completions` 的第三方上游也能被 Codex CLI 使用。

Codex CLI 使用 Responses wire API，请求 `/v1/responses`，并消费 Responses JSON 或 typed SSE 事件。Chat Completions 的请求消息、工具定义、工具调用结果以及流式 chunk 均采用不同格式，因此代理必须承担双向协议转换，而不是只改写 URL。

本机 Codex CLI 0.144.6 的实际请求已验证包含以下特征：

- `POST /v1/responses`
- `stream: true`
- `reasoning.effort: xhigh`
- Responses Items 格式的 `input`
- function、custom、tool-search 和 hosted tool 定义
- `include`、`prompt_cache_key`、`text.verbosity` 等 Responses 字段
- `GET /v1/models?client_version=...` 模型探测

参考资料：

- [OpenAI：迁移到 Responses API](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- [OpenAI：流式 Responses](https://developers.openai.com/api/docs/guides/streaming-responses)

## 2. 目标

1. 对 Codex CLI 暴露兼容的 `/v1/responses` 接口。
2. 将 Responses 请求转换为第三方上游的 `/v1/chat/completions` 请求。
3. 将非流式 Chat Completion 转换成 Responses 对象。
4. 将 Chat Completions SSE 增量转换成 Responses typed SSE。
5. 支持 Codex 核心消息与工具调用闭环，包括 function、custom 和客户端 tool-search 工具。
6. 支持 `high`、`xhigh` 等 reasoning effort，并允许按上游能力配置映射或删除。
7. 模型名称只通过配置映射，不在代码中绑定 OpenAI 模型能力。
8. 保持现有 OpenAI 普通代理和 Anthropic 代理行为兼容。
9. 增强配置校验、错误处理、连接管理、日志、安全性和测试覆盖，使脚本可用于生产部署。

## 3. 非目标

- 不在 Chat Completions 上游本地实现 OpenAI hosted web search、file search、code interpreter 等服务端工具。
- 不伪造只凭 `previous_response_id` 才能恢复的 OpenAI 服务端会话状态。
- 不实现 Responses background mode、WebSocket mode 或远端 compaction 服务。
- 不保证任意声称“OpenAI 兼容”的上游支持所有可选 Chat Completions 参数；代理提供配置映射和一次安全降级重试。
- 不更改现有 Anthropic 请求或响应的协议语义。

## 4. 方案选择

采用“`proxy.py` 内模块化协议适配器”。

转换逻辑仍位于 `proxy.py`，保持单文件部署特性，但按职责拆成清晰的函数、数据结构和状态机：

- 路由与协议分流
- Responses 请求转换
- 非流式 Chat Completion 转换
- Chat SSE 解析与 Responses SSE 状态机
- 工具类型登记与还原
- 错误归一化和兼容降级

不把所有转换分支直接堆入现有 `proxy_request()`，也暂不新增生产代码模块。

## 5. 路由与协议分流

| 本地入口 | 处理方式 |
|---|---|
| `/v1/responses` | OpenAI Responses 到 Chat 适配器 |
| `/openai/v1/responses` | OpenAI Responses 到 Chat 适配器 |
| `/openai/chat/completions` | 现有 OpenAI 直接代理 |
| `/openai/v1/chat/completions` | OpenAI 直接代理，规范化上游相对路径 |
| `/v1/chat/completions` | OpenAI 直接代理 |
| `/v1/messages*` | 保持 Anthropic 代理 |
| `/anthropic/*` | 保持 Anthropic 代理 |
| `/openai/*` | 保持 OpenAI 代理 |
| 其他 `/v1/*` | 保持现有 Anthropic fallback，除非是明确的 OpenAI 路由 |

`/v1/models` 同时存在于 OpenAI 和 Anthropic API，按以下顺序分流：

1. `/openai/v1/models` 始终走 OpenAI。
2. 根路径 `/v1/models` 带 Codex `originator`、Codex User-Agent 或 `client_version` 查询参数时走 OpenAI。
3. 其他根路径 `/v1/models` 保持 Anthropic 行为。

推荐 Codex CLI 将 provider `base_url` 配置为 `http://127.0.0.1:4000/openai/v1`，从路径上消除模型接口歧义。根路径 `/v1/responses` 仍然可用。

## 6. 请求转换

转换函数不修改传入 JSON，而是构造新的 Chat Completions 请求和一份请求级转换上下文。上下文记录原始模型别名、映射后模型、工具名称和原始工具类型，供响应还原使用。

### 6.1 消息和 Items

| Responses 输入 | Chat Completions 输出 |
|---|---|
| `instructions` | 最前面的 `system` message |
| 字符串 `input` | `user` message |
| message item | 对应 role 的 Chat message |
| `developer` role | 为第三方兼容性降级为 `system` |
| `input_text` / `output_text` | 文本 content |
| URL `input_image` | `image_url` content part |
| `function_call` | assistant `tool_calls` |
| `function_call_output` | `tool` message |
| `custom_tool_call` | assistant `tool_calls`，并在上下文记录 custom 类型 |
| `custom_tool_call_output` | `tool` message |
| reasoning item | 不发送给 Chat 上游；文本之外的加密推理内容忽略 |

连续的 assistant tool call items 应合并成合法的 assistant message。工具输出通过 `call_id` 与对应工具调用关联。

只有 `file_id` 的图片无法在 Chat 请求中安全展开，返回 `400` 并指出字段位置。无法表达且会改变语义的输入不伪装为成功。

### 6.2 工具

- Responses function tool 转换为标准 Chat function tool。
- Responses custom tool 包装为标准 Chat function tool，参数 schema 至少包含字符串字段 `input`。
- 客户端 tool-search 工具包装为标准 Chat function tool。
- Chat 不可执行的 hosted tools（例如 hosted web search）从上游工具列表移除并记录不含敏感内容的 warning。
- 工具名称重复且原始类型冲突时返回 `400`，避免响应无法无歧义地还原。
- custom tool 的 grammar/format 不能完整表达时，将约束摘要附加到 function 描述；响应阶段再把 `{"input": "..."}` 解包为 custom tool 原始输入。

### 6.3 参数

| Responses 参数 | Chat Completions 参数 |
|---|---|
| `model` | 先执行 `model_map.openai` 映射 |
| `reasoning.effort` | `reasoning_effort`，再应用配置映射 |
| `max_output_tokens` | `max_completion_tokens` |
| `text.verbosity` | `verbosity` |
| `text.format` | `response_format` |
| `stream` | `stream` |
| `parallel_tool_calls` | `parallel_tool_calls` |
| `tool_choice` | 转换为 Chat tool choice |
| `store` | 仅在配置允许时透传 |
| `prompt_cache_key` | 仅在配置允许时透传 |

未知 Responses 字段默认不发送，避免老旧第三方 API 因额外字段失败。

如果存在 `previous_response_id` 且同时提供完整 `input`，忽略 ID 并使用完整上下文；如果只有 ID 而本地无法恢复上下文，返回明确的 `400`。

## 7. 非流式响应转换

Chat Completion 转成标准 Responses 对象：

- `object` 为 `response`。
- 返回客户端原始模型别名，而不是映射后的上游模型名。
- Chat `message.content` 转成 Responses message item 的 `output_text`。
- Chat refusal 转成 `refusal` content item。
- Chat `tool_calls` 根据请求级工具登记表还原为 `function_call`、`custom_tool_call` 或 `tool_search_call`。
- 上游缺失 tool call ID 时生成请求内稳定、唯一的 ID。
- `prompt_tokens`、`completion_tokens`、`total_tokens` 转成 Responses usage，并保留 cached/reasoning token 明细。
- 缺失 usage 时补零值兼容结构，但日志中标记上游未提供 usage。
- `finish_reason=length` 转成 `incomplete`；普通停止和工具调用转成 `completed`；内容过滤保留具体原因。
- Codex 请求不使用多候选输出；上游意外返回多个 choices 时只处理 index 0 并记录 warning。

## 8. 流式响应转换

### 8.1 SSE 解析

实现增量 SSE decoder，支持：

- 任意网络字节分片
- CRLF 和 LF
- 空行事件边界
- 注释/heartbeat
- 多行 `data:`
- `[DONE]`
- 非 JSON 数据错误

不能假设一个 `httpx` chunk 对应一条 SSE event。

### 8.2 Responses 事件状态机

典型文本事件顺序：

1. `response.created`
2. `response.output_item.added`
3. `response.content_part.added`
4. 多个 `response.output_text.delta`
5. `response.output_text.done`
6. `response.content_part.done`
7. `response.output_item.done`
8. `response.completed` 或 `response.incomplete`

工具调用为每个 `choice index + tool index` 维护独立状态：

1. `response.output_item.added`
2. 多个 `response.function_call_arguments.delta`，或对应 custom/tool-search delta
3. arguments/input done 事件
4. `response.output_item.done`

所有事件带请求内单调递增的 `sequence_number`。文本和工具参数用片段列表累计，并在结束时一次 join，避免平方级字符串复制。

收到上游首个有效 chunk 后立即向客户端产生 Responses 事件。`response.completed` 需要完整输出对象，因此只保留构造最终对象所需的文本和工具参数，不缓存原始 SSE 字节流。

客户端取消或生成器异常时使用 `try/finally` 关闭上游响应。上游非法 JSON、超时或中途断连时发送标准 `error` 和 `response.failed` 事件，然后结束流。

## 9. 错误与兼容降级

- 上游 HTTP 非 2xx 不启动成功 SSE，返回规范的 OpenAI error JSON。
- 保留合理的上游 HTTP 状态码、错误类型、code 和 param。
- 对错误正文做大小限制；非 JSON 错误转换为安全文本摘要。
- 不在错误或日志中输出 Authorization、X-Api-Key、完整 prompt、图片内容或工具输出。
- 不自动重试可能已经执行的 POST。
- 如果上游以 `400/422` 明确指出某个可选参数不支持，可删除命中的 `verbosity`、`reasoning_effort`、`stream_options`、`store` 或 `prompt_cache_key` 并重试一次。
- 不因 429、5xx、读取超时或流中断自动重试，避免重复生成和计费；由 Codex CLI 自己执行上层重试。
- Responses compact、background 等无法在 Chat 上游实现的操作返回清晰的 `501/400`，不返回伪造结果。

## 10. 配置

默认配置和示例配置增加：

```yaml
model_map:
  openai:
    gpt-5.5: gpt-5.5
    gpt-5.4: gpt-5.4

compat:
  openai:
    responses_to_chat:
      enabled: true
      chat_completions_path: chat/completions
      reasoning_effort_map:
        xhigh: xhigh
        high: high
      retry_without_unsupported_optional_fields: true
```

`reasoning_effort_map` 的值可以是另一个 effort 字符串，也可以是 null，用于不接受该参数的上游。以后可以只修改 `model_map.openai` 的右侧值，将 Codex 使用的 GPT 别名映射到任意兼容 `/v1/chat/completions` 的模型。

启动时校验：

- upstream base URL scheme 和 host
- 相对 endpoint path
- 模型映射类型
- effort 映射类型和允许值
- timeout、连接上限、请求体限制等数值
- local auth 开启但 key 列表为空的错误

旧配置通过 deep merge 获得新默认项。现有 `compat.openai` 和 `compat.anthropic` 开关必须真正参与运行逻辑。

## 11. Anthropic 回归保护

- `/v1/messages`、`/v1/messages/count_tokens` 和 `/anthropic/*` 的现有路由保持。
- Anthropic model mapping 继续覆盖顶层 model 和 batch 子请求 model。
- `/v1/models` 只在明确识别为 Codex 时切到 OpenAI。
- count_tokens fallback 不再掩盖明确的 401、403、429 等错误；只对不支持 endpoint 或连接类错误使用本地估算。
- 在实现前先为现有 Anthropic 行为建立回归测试，随后再修改共享代理代码。

## 12. 安全与性能

- 本地 key 比较使用 `secrets.compare_digest`。
- 补齐 hop-by-hop header 过滤。
- JSON 请求设置可配置大小上限；同时检查 Content-Length 和实际读取长度。
- `httpx.AsyncClient` 继续按 TLS、代理和 trust_env 维度复用，并增加可配置 `Limits`。
- 超时拆分为 connect、read、write、pool；旧 `timeout_seconds` 作为兼容 fallback。
- 使用异步流和背压，不在内存中保存原始上游流。
- 日志包含 request ID、协议、路由、耗时、状态和异常类别，不含敏感正文。
- TLS 校验关闭时输出警告，但不擅自改变现有默认配置行为。
- 健康检查展示适配器是否启用和非敏感连接池配置。
- 应用 shutdown 和流取消均可靠关闭连接。

## 13. 测试计划

使用标准库 `unittest` 和项目已有的 FastAPI/httpx 能力，避免增加生产依赖。

### 13.1 请求转换

- 字符串和 Items 输入
- instructions 与 role 降级
- 文本和图片 URL
- function/custom/tool-search 工具
- 函数调用与工具输出历史
- `high`、`xhigh`、配置降级和参数删除
- 模型映射到非 GPT 名称
- structured output
- 不可转换输入和字段级错误

### 13.2 响应转换

- 普通文本、refusal、tool calls
- custom input 解包
- usage 和 details
- 缺失字段与 ID 生成
- length、content filter、异常 choices

### 13.3 SSE

- 任意字节边界和 CRLF
- 多行 data、注释、heartbeat、`[DONE]`
- 文本 delta
- 单个和并行工具调用
- 文本与工具混合
- usage 尾包
- 非法 JSON、上游断流和客户端取消
- event 顺序和 sequence number

### 13.4 路由与回归

- 根路径和 `/openai` Responses 入口
- 普通 Chat 直接代理
- Codex/Anthropic `/v1/models` 分流
- local auth 与 header 过滤
- OpenAI/Anthropic model map
- Anthropic messages、count_tokens 和 batch
- 旧配置合并

### 13.5 验收

- `python -m py_compile proxy.py`
- 完整 unittest suite
- 使用本机 Codex CLI 和假 Chat Completions 上游完成一次文本回复
- 使用本机 Codex CLI 和假上游完成一次工具调用及工具输出回传闭环
- 检查首个 Responses 事件在上游首个 chunk 后立即可见
- 并发请求和连接复用测试
- `git diff --check`

## 14. 文档与交付

README 增加：

- Codex CLI custom provider 示例，`wire_api = "responses"`
- 推荐 `base_url = "http://127.0.0.1:4000/openai/v1"`
- `gpt-5.5`、`gpt-5.4` 默认测试映射
- 映射到非 OpenAI Chat Completions 模型的示例
- stream 和 non-stream curl 验证命令
- 支持范围、降级行为和明确限制
- 生产安全建议

最终交付包含修改后的 `proxy.py`、`config.example.yaml`、本地测试用 `config.yaml`、自动化测试和 README。
