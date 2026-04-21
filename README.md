# Claude / OpenAI Local Proxy

一个面向 **Claude Code** 和 **OpenAI 兼容客户端** 的本地代理仓库。

它的目标是：

- 把 Claude Code 指到 `localhost`
- 再由本地代理转发到你的第三方上游
- 兼容一部分“上游接口比较旧、字段不全”的情况
- 临时接管 TLS/证书问题，避免 Claude Code 直接被上游证书拦住

## 目录结构

```text
claude_local_proxy_repo/
├─ proxy.py               # 主程序
├─ config.yaml            # 默认可运行配置
├─ config.example.yaml    # 配置模板
├─ requirements.txt       # Python 依赖
├─ run.ps1                # Windows PowerShell 一键启动
├─ run.bat                # Windows CMD 一键启动
├─ .gitignore
└─ README.md
```

## 功能清单

- 同时代理 **OpenAI 兼容接口** 和 **Anthropic 兼容接口**
- 支持本地 API key 鉴权
- 支持上游 API key 固定配置；留空则透传客户端的 `Authorization` / `X-Api-Key`
- 支持模型名称映射
- 流式响应直接透传
- 对较老的上游接口做了基础兼容：
  - OpenAI `chat.completion` 自动补 `usage`、`system_fingerprint`、`message.refusal` 等缺失字段
  - Anthropic `messages` 自动补 `type`、`role`、`content`、`usage`、`stop_reason`
  - Anthropic `/v1/messages/count_tokens` 如果上游不支持，可本地估算一个保底值

## 路由说明

### 本地 OpenAI 入口

- `http://127.0.0.1:4000/openai/...`

会转发到：

- `https://third-party.example.com/openai/v1/...`

### 本地 Anthropic 入口

- `http://127.0.0.1:4000/anthropic/...`

会转发到：

- `https://third-party.example.com/anthropic/v1/...`

### 给 Claude Code 用的 Anthropic 统一入口

Claude Code 推荐通过 Anthropic Messages 格式接网关，因此仓库还额外提供：

- `http://127.0.0.1:4000/v1/messages`
- `http://127.0.0.1:4000/v1/messages/count_tokens`

这两个入口会直接映射到 Anthropic 上游。

## 快速开始（Windows）

### 方式 A：PowerShell 一键运行

在仓库根目录执行：

```powershell
.\run.ps1
```

首次运行会：

- 创建 `.venv`
- 安装依赖
- 如果你删掉了 `config.yaml`，会自动从 `config.example.yaml` 复制一份
- 启动代理服务

### 方式 B：CMD 一键运行

```bat
run.bat
```

## 手动启动（通用）

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python proxy.py
```

## 配置说明

默认配置文件：`config.yaml`

### 1. 监听地址

```yaml
listen_host: 127.0.0.1
listen_port: 4000
```

建议保留 `127.0.0.1`，不要直接监听 `0.0.0.0`，除非你明确知道风险。

### 2. 上游证书问题

```yaml
allow_insecure_upstream_tls: true
```

- `true`：本地代理 -> 三方上游 这一段忽略证书校验，适合临时排障
- `false`：正常校验证书，适合长期使用

如果你的主要问题就是“Claude Code 升级后直接报证书错误”，通常先用 `true` 把链路跑通最省事。

### 3. 上游地址和 API key

```yaml
upstreams:
  openai:
    base_url: https://third-party.example.com/openai/v1
    api_key: ""
  anthropic:
    base_url: https://third-party.example.com/anthropic/v1
    api_key: ""
```

规则：

- `api_key` 留空：透传客户端自己的 key
- `api_key` 非空：始终使用这里配置的 key

### 3.1 出站代理（本地代理 -> 上游这一跳）

当上游 API 位于内网、需要翻墙、或走企业 egress 网关时，可让本地代理在转发给上游时再经过一层 http(s) 代理：

```yaml
outbound_proxy:
  enabled: true
  url: "http://127.0.0.1:7890"     # 全局默认
  openai_url: ""                    # 分协议覆盖；留空则回退到 url
  anthropic_url: ""
  trust_env: false                  # true 时读取 HTTP(S)_PROXY / NO_PROXY 环境变量
```

要点：

- 仅支持 `http://` 与 `https://` 两种 scheme（不支持 socks5）。
- `openai_url` / `anthropic_url` 可以让两条链路各自走不同出站代理。
- 默认 `trust_env: false`，避免系统 `HTTP_PROXY` 意外拦走本机访问上游的流量；如果你就是希望沿用系统代理设置，把它置为 `true`。
- 关闭时（`enabled: false` 或 `url` 为空）行为与旧版本一致：本地代理直连上游。
- 运行后可通过 `/healthz` 的 `outbound_proxy` 字段确认生效情况。

### 4. 本地代理鉴权

```yaml
local_auth:
  enabled: true
  api_keys:
    - local-dev-token
  accept_bearer: true
  accept_x_api_key: true
```

这层鉴权是给 **localhost 代理** 自己用的，不是给上游的。

建议保持开启。

### 5. 模型映射

```yaml
model_map:
  openai:
    gpt-4o-mini: upstream-gpt-model
  anthropic:
    claude-sonnet-4-5: upstream-claude-model
```

左边是客户端传入的模型名，右边是上游真实模型名。

## Claude Code 对接

Claude Code 走 Anthropic Messages 网关时，核心是把 `ANTHROPIC_BASE_URL` 指到本地代理。

`%USERPROFILE%\.claude\settings.json` 示例：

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

说明：

- `ANTHROPIC_BASE_URL`：把 Claude Code 指向本地代理
- `ANTHROPIC_AUTH_TOKEN`：作为本地代理的 Bearer token
- `NO_PROXY`：避免本机代理流量再被系统代理转走
- `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`：当上游 Anthropic 接口较旧时更稳

## OpenAI 客户端对接

如果你还有别的 OpenAI SDK / 工具，也可以接入本代理：

- Base URL: `http://127.0.0.1:4000/openai`
- API key: `local-dev-token`

## 健康检查

启动后访问：

```text
http://127.0.0.1:4000/healthz
```

正常会返回类似：

```json
{
  "ok": true,
  "listen": "127.0.0.1:4000",
  "openai_base": "https://third-party.example.com/openai/v1",
  "anthropic_base": "https://third-party.example.com/anthropic/v1",
  "verify_upstream_tls": false
}
```

## 常见排查

### 1. Claude Code 还是报连接失败

先看代理是否启动：

- `http://127.0.0.1:4000/healthz`

再检查：

- `settings.json` 是否真的保存到了 `%USERPROFILE%\.claude\settings.json`
- `ANTHROPIC_BASE_URL` 是否写成了 `http://127.0.0.1:4000`
- `ANTHROPIC_AUTH_TOKEN` 是否和 `config.yaml` 的 `local_auth.api_keys` 对应

### 2. 上游还是报证书错误

把：

```yaml
allow_insecure_upstream_tls: true
```

确认打开。

这会让 **代理到上游** 这一跳临时忽略证书校验。

### 3. Claude Code 请求到了代理，但上游 404 或字段不兼容

优先检查：

- `model_map` 是否需要映射
- 上游是否真的支持 `v1/messages`
- 上游是否支持 `stream`
- 是否需要把 `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` 设成 `1`

## 方案二：Claude Code 回退版本（备选）

如果你当前是通过下面这条命令安装的：

```bash
npm install -g @anthropic-ai/claude-code
```

可以把“回退旧版 + 冻结自动更新”作为备选方案。

### 先冻结自动更新

在 `%USERPROFILE%\.claude\settings.json` 里加：

```json
{
  "env": {
    "DISABLE_AUTOUPDATER": "1"
  }
}
```

### 查看当前版本

```bash
claude --version
```

### npm 方式回退

先查看可安装版本：

```bash
npm view @anthropic-ai/claude-code versions --json
```

再安装目标版本：

```bash
npm install -g @anthropic-ai/claude-code@2.1.112
```

安装后再次确认：

```bash
claude --version
```

### 官方原生安装器回退

如果 npm 回退不理想，可以改用官方安装器直接安装指定版本或 stable 版本。

Windows PowerShell：

安装 stable：

```powershell
& ([scriptblock]::Create((irm https://claude.ai/install.ps1))) stable
```

安装指定版本：

```powershell
& ([scriptblock]::Create((irm https://claude.ai/install.ps1))) 2.1.89
```

> 更稳妥的实际策略：
>
> 1. 先用本地代理恢复可用
> 2. 再禁用自动更新
> 3. 如仍需验证旧行为，再回退 Claude Code 版本

## 推荐使用顺序

### 最稳妥

1. 先运行本地代理
2. 把 Claude Code 指向 `http://127.0.0.1:4000`
3. 用 `allow_insecure_upstream_tls: true` 先恢复可用
4. 跑通后再考虑是否修复上游证书链

### 备选

1. 冻结 Claude Code 自动更新
2. 回退到你此前确认稳定的版本
3. 保留本地代理，以后升级时依旧能挡住上游兼容问题

## 安全提醒

- `allow_insecure_upstream_tls: true` 只建议用于排障或内网受控环境
- 本地代理建议只监听 `127.0.0.1`
- `local_auth.enabled` 建议保持 `true`
- 如果要长期使用，最好还是补齐上游证书链，而不是一直忽略证书校验
