# Codex Responses to Chat Completions Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Codex CLI's `/v1/responses` protocol work against arbitrary third-party `/v1/chat/completions` upstreams without regressing the existing Anthropic proxy.

**Architecture:** Keep all production behavior in `proxy.py`, but introduce explicit request-conversion, response-conversion, SSE-decoding, streaming-state, and route-dispatch boundaries. Use request-scoped context to remember the original model alias and tool kinds so Chat Completions output can be reconstructed as Responses JSON or typed SSE. Preserve the existing generic proxy and Anthropic paths, while hardening shared configuration, authentication, connection pooling, body limits, errors, and logging.

**Tech Stack:** Python 3.12, FastAPI, Starlette streaming responses, httpx async clients and mock transports, PyYAML, standard-library `unittest`/`asyncio`/`dataclasses`/`logging`.

---

## File Structure

| Path | Responsibility |
|---|---|
| `proxy.py` | Existing proxy plus configuration validation, Responses-to-Chat request conversion, Chat-to-Responses conversion, SSE decoder/state machine, route dispatch, error normalization, and runtime hardening. |
| `tests/__init__.py` | Marks the test directory as a package for targeted unittest execution. |
| `tests/test_proxy.py` | Unit, async streaming, FastAPI integration, security, configuration, OpenAI, and Anthropic regression tests. |
| `tests/fixtures/codex_text_request.json` | Sanitized minimal Codex Responses text request. |
| `tests/fixtures/function_round_trip.json` | Function definition/call/output canonical fixture. |
| `tests/fixtures/custom_round_trip.json` | Custom `apply_patch` definition/call/output canonical fixture. |
| `tests/fixtures/tool_search_round_trip.json` | Client tool-search definition/call/output canonical fixture. |
| `tests/fixtures/chat_text_stream.sse` | Canonical Chat Completions text SSE input. |
| `tests/fixtures/responses_text_stream.sse` | Expected Responses typed SSE output. |
| `tests/fixtures/responses_function_stream.sse` | Expected function-call typed SSE output. |
| `tests/fixtures/responses_custom_stream.sse` | Expected custom-tool typed SSE output. |
| `tests/fixtures/responses_tool_search_stream.sse` | Expected client tool-search typed SSE output. |
| `tests/fixtures/codex_models_response.json` | Sanitized Codex 0.144.6 model-discovery envelope used by route and CLI acceptance tests. |
| `tests/codex_cli_acceptance.py` | Reproducible loopback fake Chat upstream plus proxy/Codex CLI acceptance harness. |
| `config.example.yaml` | Documented production-safe defaults and identity test mappings for `gpt-5.5` and `gpt-5.4`. |
| `config.yaml` | Ignored local runtime config updated with identity mappings for immediate testing. |
| `README.md` | Codex setup, protocol flow, configuration, compatibility limits, curl checks, and production guidance. |

Do not create another production Python module. If `proxy.py` becomes long, keep navigation clear with short section comments and cohesive helpers rather than hiding state in global variables.

## Task 1: Establish the Test Harness and Existing-Behavior Baseline

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/test_proxy.py`
- Modify: `proxy.py:554-598`

Use @superpowers:test-driven-development for every behavior change in this and later tasks.

- [ ] **Step 0: Record the implementation baseline**

Run `git rev-parse HEAD` and retain the exact SHA in the execution notes as `BASELINE_SHA`. Final
repository inspection must use `git diff --stat <BASELINE_SHA>..HEAD`; do not assume a fixed number
of commits.

- [ ] **Step 1: Create an empty test package**

Create `tests/__init__.py` with no runtime code.

- [ ] **Step 2: Write the initial test helpers and baseline tests**

Add these imports and helpers to `tests/test_proxy.py`:

```python
from __future__ import annotations

import json
import unittest
from copy import deepcopy
from typing import Any, Callable

import httpx

from proxy import DEFAULT_CONFIG, ProxyConfig, apply_model_map, build_app, deep_merge


class RecordingPool:
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return handler(request)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(record))

    def get(self, protocol: str) -> httpx.AsyncClient:
        return self.client

    async def aclose(self) -> None:
        await self.client.aclose()


def test_config(**overrides: Any) -> ProxyConfig:
    data = deep_merge(deepcopy(DEFAULT_CONFIG), overrides)
    data["local_auth"]["enabled"] = False
    data["allow_insecure_upstream_tls"] = False
    return ProxyConfig(data=data)


class ExistingBehaviorTests(unittest.TestCase):
    def test_deep_merge_preserves_nested_defaults(self) -> None:
        merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})
        self.assertEqual(merged, {"a": {"b": 3, "c": 2}})

    def test_anthropic_batch_model_map_is_preserved(self) -> None:
        body = {
            "model": "claude-client",
            "requests": [{"params": {"model": "claude-client"}}],
        }
        mapped = apply_model_map(body, {"claude-client": "claude-upstream"})
        self.assertEqual(mapped["model"], "claude-upstream")
        self.assertEqual(mapped["requests"][0]["params"]["model"], "claude-upstream")
```

Add an async regression test proving the existing explicit Anthropic prefix still proxies successfully:

```python
class ExistingRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_anthropic_prefixed_messages_route_remains_available(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(
                200,
                json={"content": "ok"},
                request=request,
            )
        )
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            response = await client.post(
                "/anthropic/messages",
                json={"model": "claude-test", "messages": []},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(pool.requests[0].url.path, "/anthropic/v1/messages")
        self.assertEqual(response.json(), {"content": "ok"})
        await pool.aclose()
```

This is deliberately a baseline assertion: the current explicit prefix does not inject the
Anthropic `type` for the relative `messages` path. Add the desired normalization as a separate
red test in the later canonical-path/Anthropic task.

- [ ] **Step 3: Run the baseline tests and verify the injection test fails**

Run:

```bash
.venv/bin/python -m unittest tests.test_proxy -v
```

Expected: helper tests pass; route test fails with `build_app() got an unexpected keyword argument 'pool'`.

- [ ] **Step 4: Add dependency injection without changing production behavior**

Change the app factory signature and pool initialization:

```python
def build_app(cfg: ProxyConfig, pool: Optional[ClientPool] = None) -> FastAPI:
    pool = pool or ClientPool(cfg)
```

Keep lifespan shutdown calling `pool.aclose()` so test and production clients both close cleanly.

- [ ] **Step 5: Run the baseline tests**

Run:

```bash
.venv/bin/python -m unittest tests.test_proxy -v
```

Expected: all Task 1 tests pass.

- [ ] **Step 6: Commit the baseline**

```bash
git add proxy.py tests/__init__.py tests/test_proxy.py
git commit -m "test: establish proxy regression harness"
```

## Task 2: Add Configuration Validation and Shared Runtime Hardening

**Files:**
- Modify: `proxy.py:19-191,306-390`
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing tests for defaults and validation**

Add tests asserting:

```python
class ConfigTests(unittest.TestCase):
    def test_default_openai_model_mappings_are_identity_mappings(self) -> None:
        self.assertEqual(DEFAULT_CONFIG["model_map"]["openai"]["gpt-5.5"], "gpt-5.5")
        self.assertEqual(DEFAULT_CONFIG["model_map"]["openai"]["gpt-5.4"], "gpt-5.4")

    def test_read_timeout_falls_back_to_legacy_timeout(self) -> None:
        cfg = test_config(timeout_seconds=321, http_client={"read_timeout_seconds": None})
        self.assertEqual(cfg.httpx_timeout.read, 321)

    def test_invalid_upstream_url_is_rejected(self) -> None:
        data = deep_merge(deepcopy(DEFAULT_CONFIG), {"upstreams": {"openai": {"base_url": "file:///tmp/api"}}})
        with self.assertRaisesRegex(ValueError, "upstreams.openai.base_url"):
            ProxyConfig(data=data)

    def test_non_positive_request_limit_is_rejected(self) -> None:
        data = deep_merge(deepcopy(DEFAULT_CONFIG), {"max_request_body_bytes": 0})
        with self.assertRaisesRegex(ValueError, "max_request_body_bytes"):
            ProxyConfig(data=data)
```

Add tests for every `responses_to_chat` default, malformed effort maps, invalid model-map types,
absolute or parent-traversing `chat_completions_path`, non-positive timeout/pool limits, pool
relationships (`max_keepalive_connections <= max_connections`), and enabled local auth with no
keys.

- [ ] **Step 2: Run the new config tests and verify failure**

Run:

```bash
.venv/bin/python -m unittest tests.test_proxy.ConfigTests -v
```

Expected: FAIL because the new defaults, validation, and `httpx_timeout` property do not exist.

- [ ] **Step 3: Add exact defaults and `ProxyConfig` validation**

Extend `DEFAULT_CONFIG` with the values approved in the spec:

```python
"max_request_body_bytes": 32 * 1024 * 1024,
"http_client": {
    "connect_timeout_seconds": 10,
    "read_timeout_seconds": None,
    "write_timeout_seconds": 60,
    "pool_timeout_seconds": 10,
    "max_connections": 100,
    "max_keepalive_connections": 20,
    "keepalive_expiry_seconds": 30,
},
"model_map": {
    "openai": {"gpt-5.5": "gpt-5.5", "gpt-5.4": "gpt-5.4"},
    "anthropic": {},
},
```

Add `compat.openai.responses_to_chat` exactly as specified in the design. Add `ProxyConfig.__post_init__()`, `validate()`, `httpx_timeout`, `httpx_limits`, `max_request_body_bytes`, and `responses_to_chat` accessors. Validate URLs with `urlsplit`, relative paths without scheme/host/`..`, allowed effort values `{none, minimal, low, medium, high, xhigh}`, booleans, and positive numeric limits.

`ProxyConfig.load()` must still deep-merge legacy YAML before validation.

- [ ] **Step 4: Write failing tests for body limits, constant-time auth behavior, and header filtering**

Add tests that:

- reject `Content-Length` above the configured limit before reading;
- reject negative, non-decimal, and duplicated/conflicting `Content-Length` values as `400`;
- reject an actual JSON body above the limit even without Content-Length, using multiple ASGI body frames and proving the reader stops once `limit + 1` bytes are observed;
- accept a configured bearer key and reject a wrong one;
- remove `connection`, `keep-alive`, `proxy-authenticate`, `proxy-authorization`, `proxy-connection`, `te`, `trailer`, `transfer-encoding`, `upgrade`, `host`, `content-length`, and `accept-encoding` from upstream headers;
- remove extension headers named by `Connection`, for example `Connection: Foo` plus `Foo: secret`, in both upstream requests and downstream responses.
- construct a real `ClientPool` with an injectable `AsyncClient` factory, prove repeated gets for the same `(verify_tls, proxy_url, trust_env)` key return the same client, prove distinct proxy keys return distinct clients, and prove `aclose()` closes each constructed client once.

Use a direct ASGI `Request` with a controlled `receive` function for body-limit assertions and
direct request/response header-helper assertions for header names.

- [ ] **Step 5: Run the security tests and verify failure**

Run:

```bash
.venv/bin/python -m unittest tests.test_proxy.ConfigTests tests.test_proxy.SecurityTests -v
```

Expected: body-limit and expanded header-filter tests fail.

- [ ] **Step 6: Implement shared hardening**

Change `read_request_body` to accept `cfg` and enforce both declared and actual byte lengths
without first buffering an unbounded request:

```python
async def read_request_body(request: Request, cfg: ProxyConfig) -> tuple[Any, bytes | None]:
    validate_content_length(request.scope["headers"], cfg.max_request_body_bytes)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cfg.max_request_body_bytes:
            raise HTTPException(status_code=413, detail="request body too large")
        chunks.append(chunk)
    raw = b"".join(chunks)
    # Preserve the existing JSON parsing behavior below this guard.
```

Reject malformed, negative, and conflicting Content-Length as `400`. Replace set membership for
submitted local keys with `any(secrets.compare_digest(presented, key) for key in valid_keys)`.
Implement one shared hop-by-hop helper that combines the fixed RFC header set with tokens parsed
from every `Connection` value, and use it in both `filter_headers_for_upstream()` and
`extract_response_headers()`. Update `ClientPool.get()` to construct clients with
`cfg.httpx_timeout` and `cfg.httpx_limits`. Give `ClientPool.__init__` an optional async-client
factory for tests; production defaults to `httpx.AsyncClient`, and pooling/key/close logic remains
the same code path in both modes.

- [ ] **Step 7: Run all tests**

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Expected: all tests pass.

- [ ] **Step 8: Commit runtime hardening**

```bash
git add proxy.py tests/test_proxy.py
git commit -m "feat: validate and harden proxy runtime config"
```

## Task 3: Convert Responses Messages and Parameters to Chat Completions

**Files:**
- Modify: `proxy.py` after `apply_model_map`
- Modify: `tests/test_proxy.py`
- Create: `tests/fixtures/codex_text_request.json`

- [ ] **Step 1: Add the sanitized Codex request fixture**

Create `tests/fixtures/codex_text_request.json`:

```json
{
  "model": "gpt-5.5",
  "instructions": "You are a coding assistant.",
  "input": [
    {
      "type": "message",
      "role": "developer",
      "content": [{"type": "input_text", "text": "Follow repository rules."}]
    },
    {
      "type": "message",
      "role": "user",
      "content": [{"type": "input_text", "text": "Inspect the project."}]
    }
  ],
  "reasoning": {"effort": "xhigh"},
  "text": {"verbosity": "low", "format": {"type": "text"}},
  "max_output_tokens": 4096,
  "parallel_tool_calls": true,
  "store": false,
  "stream": true,
  "include": ["reasoning.encrypted_content"],
  "prompt_cache_key": "sanitized-cache-key",
  "client_metadata": {"client": "codex-cli", "version": "0.144.6"}
}
```

- [ ] **Step 2: Write failing request-conversion tests**

Import the planned API:

```python
from proxy import AdapterError, responses_to_chat_request
```

Test the fixture with a model map of `{"gpt-5.5": "third-party-coder"}` and assert:

```python
chat_body, context = responses_to_chat_request(body, model_map, compat)
self.assertEqual(chat_body["model"], "third-party-coder")
self.assertEqual(context.client_model, "gpt-5.5")
self.assertEqual(chat_body["messages"][0], {"role": "system", "content": "You are a coding assistant."})
self.assertEqual(chat_body["messages"][1]["role"], "system")
self.assertEqual(chat_body["messages"][2]["role"], "user")
self.assertEqual(chat_body["reasoning_effort"], "xhigh")
self.assertEqual(chat_body["max_completion_tokens"], 4096)
self.assertEqual(chat_body["verbosity"], "low")
self.assertNotIn("store", chat_body)
self.assertNotIn("prompt_cache_key", chat_body)
self.assertNotIn("include", chat_body)
self.assertNotIn("client_metadata", chat_body)
self.assertNotIn("response_format", chat_body)
```

Add table-driven tests for string input, `output_text`, URL `input_image`, reasoning history items
being ignored, effort remapping (`xhigh -> high`), effort deletion (`xhigh -> None`),
`json_object`, `json_schema`, unknown formats, missing model, `previous_response_id`,
`conversation`, and file-ID-only images. Add positive and negative tests for
`send_stream_options`, `pass_store`, and `pass_prompt_cache_key`; when stream options are enabled,
assert exact `{"include_usage": true}` output.

- [ ] **Step 3: Run request tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.ResponsesRequestTests -v
```

Expected: FAIL because adapter types and conversion helpers do not exist.

- [ ] **Step 4: Implement request context and message/parameter conversion**

Add:

```python
class AdapterError(ValueError):
    def __init__(self, message: str, *, param: Optional[str] = None, status_code: int = 400) -> None:
        super().__init__(message)
        self.param = param
        self.status_code = status_code


@dataclass
class ResponsesRequestContext:
    client_model: str
    upstream_model: str
    stream: bool
    tool_kinds: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def responses_to_chat_request(
    body: Any,
    model_map: dict[str, str],
    compat: dict[str, Any],
) -> tuple[dict[str, Any], ResponsesRequestContext]:
    ...
```

Implement small helpers `convert_response_input`, `convert_message_content`, `convert_text_format`, and `map_reasoning_effort`. Build a new dict rather than mutating `body`. Reject stateful fields and semantics-changing unsupported content using `AdapterError(param=...)`.

Only allowlist parameters defined in the spec. `store`, `prompt_cache_key`, and `stream_options`
depend on their exact config flags. Drop observed but unsupported metadata such as `include` and
`client_metadata`. Ignore reasoning history items, including encrypted reasoning content, without
logging their content. Do not add tool conversion in this task; an absent/empty tools array is
allowed, while a non-empty tools array can temporarily raise
`AdapterError("tool conversion not initialized", param="tools")` until Task 4. Keep Task 3 tests
tool-free.

- [ ] **Step 5: Run request tests**

```bash
.venv/bin/python -m unittest tests.test_proxy.ResponsesRequestTests -v
```

Expected: all Task 3 tests pass.

- [ ] **Step 6: Commit core request conversion**

```bash
git add proxy.py tests/test_proxy.py tests/fixtures/codex_text_request.json
git commit -m "feat: convert Responses messages to chat requests"
```

## Task 4: Convert Function, Custom, and Client Tool-Search Round Trips

**Files:**
- Modify: `proxy.py` request-conversion section
- Modify: `tests/test_proxy.py`
- Create: `tests/fixtures/function_round_trip.json`
- Create: `tests/fixtures/custom_round_trip.json`
- Create: `tests/fixtures/tool_search_round_trip.json`

- [ ] **Step 1: Add minimal canonical round-trip fixtures**

Each fixture must contain `tools`, a prior call item, and its output item. Use these exact distinguishing shapes:

```json
{"type":"function","name":"exec_command","description":"Run a command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"],"additionalProperties":false},"strict":false}
```

```json
{"type":"custom","name":"apply_patch","description":"Apply a patch","format":{"type":"text"}}
```

```json
{"type":"tool_search","execution":"client","description":"Find deferred tools","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}}
```

Use `call_fn`, `call_custom`, and `call_search` as stable call IDs. Tool outputs must use `function_call_output`, `custom_tool_call_output`, and `tool_search_output`, respectively.

- [ ] **Step 2: Write failing tool-conversion tests**

Assert:

- function definitions become externally tagged Chat function tools;
- custom tools become Chat functions with required string `input`;
- the custom grammar/format summary is added to the description;
- client tool-search becomes the reserved `codex_tool_search_proxy` function using the original parameters;
- prior call items become assistant `tool_calls` and outputs become matching tool messages;
- `tool_search_output` content is deterministic compact JSON;
- `tool_search_output.tools` registers loaded function/custom tool kinds in the request context but does not append those loaded definitions to the current top-level Chat `tools` list;
- explicit function, custom, and client tool-search `tool_choice` values map to their exact Chat-visible function names;
- hosted `web_search` is dropped in auto mode with a context warning;
- a forced dropped hosted tool raises `AdapterError`;
- `tool_choice=required` with no remaining executable tool raises `AdapterError`;
- the reserved wrapper name always raises `AdapterError`, while duplicate names raise only when their original tool kinds conflict.

- [ ] **Step 3: Run tool tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.ToolConversionTests -v
```

Expected: FAIL because tool conversion is not implemented.

- [ ] **Step 4: Implement tool registration and input history conversion**

Add constants and helpers:

```python
TOOL_SEARCH_PROXY_NAME = "codex_tool_search_proxy"
EXECUTABLE_RESPONSES_TOOLS = {"function", "custom", "tool_search"}


def convert_response_tools(
    tools: Any,
    tool_choice: Any,
    context: ResponsesRequestContext,
) -> tuple[list[dict[str, Any]], Any]:
    ...


def convert_call_item_to_chat(item: dict[str, Any], context: ResponsesRequestContext) -> dict[str, Any]:
    ...


def convert_call_output_to_chat(item: dict[str, Any], context: ResponsesRequestContext) -> dict[str, Any]:
    ...


def register_tool_search_output_tools(item: dict[str, Any], context: ResponsesRequestContext) -> None:
    ...
```

Register tool kind by the Chat-visible name. For custom calls, wrap raw input with `json.dumps({"input": raw_input}, separators=(",", ":"), ensure_ascii=False)`. For tool-search call history, use the reserved wrapper name and serialize `arguments` to Chat function arguments. Aggregate adjacent assistant tool calls in input order before appending tool output messages.

When converting `tool_search_output`, first validate and register each returned function/custom
definition in `context.tool_kinds`, then serialize only `{execution, tools}` into the matching Chat
tool message. These loaded definitions are historical metadata for response reconstruction; only
the request's top-level `tools` array controls what is actually sent as executable Chat tools.

- [ ] **Step 5: Run all request/tool tests**

```bash
.venv/bin/python -m unittest tests.test_proxy.ResponsesRequestTests tests.test_proxy.ToolConversionTests -v
```

Expected: all pass.

- [ ] **Step 6: Commit tool conversion**

```bash
git add proxy.py tests/test_proxy.py tests/fixtures/function_round_trip.json tests/fixtures/custom_round_trip.json tests/fixtures/tool_search_round_trip.json
git commit -m "feat: bridge Codex tool calls to chat functions"
```

## Task 5: Convert Non-Streaming Chat Completions to Responses Objects

**Files:**
- Modify: `proxy.py` after request-conversion helpers
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing response-conversion tests**

Import and test:

```python
from proxy import chat_completion_to_response
```

Cover:

1. Text content becomes one completed Responses message with one `output_text` part.
2. `refusal` becomes a refusal content part.
3. function calls preserve `name`, `arguments`, and `call_id`.
4. custom calls unwrap valid `{"input":"..."}` and fall back to raw arguments if invalid.
5. tool-search calls return `{type:"tool_search_call", execution:"client", arguments:<parsed-or-raw>}`.
6. upstream model is replaced by `context.client_model`.
7. missing IDs/timestamps/usage receive valid compatibility values.
8. usage details map cached and reasoning tokens.
9. `finish_reason=length` produces `status=incomplete` and `incomplete_details.reason=max_output_tokens`.
10. `finish_reason=content_filter` produces an incomplete response with a preserved, specific reason.
11. ordinary `stop` and `tool_calls` finishes produce completed responses.
12. text and tool calls in the same choice preserve both output items in order.
13. multiple choices use only index 0 and append a warning.
14. a custom/function definition learned from `tool_search_output.tools` is reconstructed as the correct Responses item kind when the upstream invokes it later in the same request history.

Use a context with explicit tool kinds rather than depending on request conversion in every response unit test.

- [ ] **Step 2: Run response tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.NonStreamingResponseTests -v
```

Expected: FAIL because `chat_completion_to_response` does not exist.

- [ ] **Step 3: Implement response builders**

Add cohesive helpers:

```python
def empty_responses_usage() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0,
    }


def build_response_envelope(
    context: ResponsesRequestContext,
    *,
    response_id: str,
    created_at: int,
    status: str,
    output: list[dict[str, Any]],
    usage: Optional[dict[str, Any]],
    error: Optional[dict[str, Any]] = None,
    incomplete_details: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    ...


def chat_completion_to_response(payload: Any, context: ResponsesRequestContext) -> dict[str, Any]:
    ...
```

Output item IDs and missing call IDs must be unique inside the request and stable between `output_item.added`, `output_item.done`, and the terminal response. Use generated IDs once and retain them in item state rather than regenerating.

- [ ] **Step 4: Run response tests**

```bash
.venv/bin/python -m unittest tests.test_proxy.NonStreamingResponseTests -v
```

Expected: all pass.

- [ ] **Step 5: Commit non-streaming conversion**

```bash
git add proxy.py tests/test_proxy.py
git commit -m "feat: convert chat completions to Responses objects"
```

## Task 6: Implement a Correct Incremental SSE Decoder

**Files:**
- Modify: `proxy.py` before streaming translator classes
- Modify: `tests/test_proxy.py`
- Create: `tests/fixtures/chat_text_stream.sse`

- [ ] **Step 1: Add the canonical Chat text stream**

Create `tests/fixtures/chat_text_stream.sse` with CRLF event boundaries and a final usage chunk:

```text
data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1787144000,"model":"mapped-model","choices":[{"index":0,"delta":{"role":"assistant","content":"hel"},"finish_reason":null}]}

data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1787144000,"model":"mapped-model","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}

data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1787144000,"model":"mapped-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1787144000,"model":"mapped-model","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":1}}}

data: [DONE]

```

Store the file with normal LF in git; tests construct CRLF and arbitrary byte splits programmatically.

- [ ] **Step 2: Write failing decoder tests**

Test an `SSEDecoder.feed(bytes) -> list[SSEEvent]` plus `finish()` API. Cover:

- one complete event;
- one byte at a time;
- CRLF split between `\r` and `\n`;
- comments and heartbeat-only events;
- multi-line `data:` joined with `\n`;
- optional `event:` and `id:` fields;
- final event without trailing blank line;
- invalid UTF-8 raising `AdapterError`.

- [ ] **Step 3: Run decoder tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.SSEDecoderTests -v
```

Expected: FAIL because the decoder does not exist.

- [ ] **Step 4: Implement the decoder without assuming chunk boundaries**

Add:

```python
@dataclass(frozen=True)
class SSEEvent:
    data: str
    event: Optional[str] = None
    event_id: Optional[str] = None


class SSEDecoder:
    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        ...

    def finish(self) -> list[SSEEvent]:
        ...
```

Normalize CRLF only after complete line boundaries are available. Ignore comments. Preserve empty data lines according to SSE rules. Decode a completed event as UTF-8 and raise a param-free `AdapterError` on invalid bytes.

- [ ] **Step 5: Run decoder tests**

```bash
.venv/bin/python -m unittest tests.test_proxy.SSEDecoderTests -v
```

Expected: all pass.

- [ ] **Step 6: Commit the decoder**

```bash
git add proxy.py tests/test_proxy.py tests/fixtures/chat_text_stream.sse
git commit -m "feat: parse upstream SSE incrementally"
```

## Task 7: Translate Chat SSE into Responses Typed Events

**Files:**
- Modify: `proxy.py` after `SSEDecoder`
- Modify: `tests/test_proxy.py`
- Create: `tests/fixtures/responses_text_stream.sse`
- Create: `tests/fixtures/responses_function_stream.sse`
- Create: `tests/fixtures/responses_custom_stream.sse`
- Create: `tests/fixtures/responses_tool_search_stream.sse`

- [ ] **Step 1: Handwrite canonical expected streams and failing text tests**

Before implementing the translator, handwrite all four expected Responses SSE fixtures from the
approved wire contract using fixed IDs and sequence numbers. Do not generate golden files from the
implementation under test. Then define a helper that feeds the Chat fixture in every split position
and parses emitted `data:` JSON. Assert the text event types are exactly:

```python
[
    "response.created",
    "response.output_item.added",
    "response.content_part.added",
    "response.output_text.delta",
    "response.output_text.delta",
    "response.output_text.done",
    "response.content_part.done",
    "response.output_item.done",
    "response.completed",
]
```

Assert sequence numbers are `0..N-1`, the two deltas are `hel` and `lo`, all item IDs agree,
the finish chunk does not prematurely emit the terminal event, the independent
`choices: [], usage: ...` tail is incorporated, and only `[DONE]` produces the terminal response.
The terminal response must contain `hello`, use the client model alias, and preserve cached and
reasoning usage details. Add a no-usage stream and assert the final compatibility usage is the
documented zero structure.

- [ ] **Step 2: Write failing tool-stream tests**

Use Chat chunks where multiple choice indices and two tool-call indices interleave, plus a mixed
text-and-tool stream. Assert:

- independent state per `(choice index, tool index)` pair;
- function delta/done events use `response.function_call_arguments.*`;
- custom events unwrap `input` only after full JSON is available; when incremental unwrapping is ambiguous they still emit one `response.custom_tool_call_input.delta` containing the complete unwrapped input, followed by `response.custom_tool_call_input.done`;
- tool-search emits only `response.output_item.added` and `response.output_item.done`, with the final parsed arguments and `execution=client`;
- mixed text and tool calls preserve both item sequences and terminal output order;
- missing upstream IDs are synthesized once and reused;
- `[DONE]` without a finish chunk still closes open items and produces a terminal event.

Add failure tests for invalid JSON data, upstream `error` payloads, silent EOF without `[DONE]`,
premature iterator exceptions, and `finish_reason=length`. For every failure, assert a standard
`error` event followed by `response.failed`, no `response.completed`, monotonically increasing
sequence numbers, and finalized/consistent item IDs where applicable.

- [ ] **Step 3: Run stream translator tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.ResponsesStreamTests -v
```

Expected: FAIL because streaming translator types do not exist.

- [ ] **Step 4: Implement the streaming state machine**

Add:

```python
@dataclass
class StreamToolState:
    output_index: int
    item_id: str
    call_id: str
    name: str
    kind: str
    argument_parts: list[str] = field(default_factory=list)
    added: bool = False


class ResponsesStreamTranslator:
    def __init__(self, context: ResponsesRequestContext) -> None:
        ...

    def translate(self, event: SSEEvent) -> list[bytes]:
        ...

    def finish(self, error: Optional[Exception] = None) -> list[bytes]:
        ...
```

Use a single `emit(event_type, **fields)` helper that increments `sequence_number` and returns UTF-8 `data: <compact-json>\n\n`. Accumulate text and tool arguments as lists. Emit `response.created` on the first valid upstream payload, not before the upstream connection succeeds. Finalize all open items before `response.completed`, `response.incomplete`, or `response.failed`.

For custom arguments, keep raw Chat argument deltas for reconstruction. If incremental JSON
unwrapping is ambiguous, wait until the wrapper is complete, then emit one delta containing the
entire unwrapped custom input immediately before the done event. Never emit a done event without a
preceding custom-input delta.

- [ ] **Step 5: Verify output against the prewritten canonical fixtures**

Compare translator output byte-for-byte with all four prewritten typed-SSE fixtures using an
injectable fixed ID factory. Keep production defaults using `secrets.token_hex`; tests use the
deterministic factory. The text fixture includes a separate usage tail; function, custom, and
tool-search fixtures lock the exact event names and item schemas. If output differs, inspect the
contract and implementation; never rewrite the fixture merely to match current output.

- [ ] **Step 6: Run all SSE tests**

```bash
.venv/bin/python -m unittest tests.test_proxy.SSEDecoderTests tests.test_proxy.ResponsesStreamTests -v
```

Expected: all pass for every chunk split.

- [ ] **Step 7: Commit typed streaming conversion**

```bash
git add proxy.py tests/test_proxy.py tests/fixtures/responses_text_stream.sse tests/fixtures/responses_function_stream.sse tests/fixtures/responses_custom_stream.sse tests/fixtures/responses_tool_search_stream.sse
git commit -m "feat: translate chat streams to Responses events"
```

## Task 8: Integrate the Non-Streaming Adapter and Core Responses Routes

**Files:**
- Modify: `proxy.py:318-598` and adapter sections
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing `/v1/responses` integration tests**

Using `RecordingPool` and `httpx.ASGITransport`, cover both:

```python
for path in ("/v1/responses", "/openai/v1/responses"):
    non_stream_body = {**request_body, "stream": False}
    response = await client.post(path, json=non_stream_body)
```

Assert the upstream path ends in exactly `/v1/chat/completions`, never `/v1/v1/chat/completions`, the upstream JSON is converted, auth headers are preserved/replaced according to config, and the returned body is a Responses object.

- [ ] **Step 2: Run non-streaming integration tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.NonStreamingAdapterIntegrationTests -v
```

Expected: FAIL because routes still send root `/v1/*` to Anthropic and no adapter handler exists.

- [ ] **Step 3: Implement canonical URL handling and the non-streaming adapter path**

Add:

```python
def canonical_api_path(path: str) -> str:
    clean = path.lstrip("/")
    return clean[3:] if clean.startswith("v1/") else clean


def build_upstream_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    clean = path.lstrip("/")
    if base.endswith("/v1") and clean.startswith("v1/"):
        clean = clean[3:]
    return f"{base}/{clean}"
```

Add `handle_openai_responses`, `send_chat_request`, and `adapter_error_response` helpers. This task
handles only successful non-streaming upstream responses and adapter validation errors; error-body
normalization and retry arrive in Task 10.

The adapter handler must:

1. authenticate locally;
2. read and validate JSON with the configured limit;
3. convert request and context;
4. build the relative configured Chat path;
5. build an httpx request and always call `client.send(request, stream=True)` so only response headers are acquired initially, even when the client requested `stream=false`;
6. for a successful non-stream response only, call `aread()`, decode JSON, and convert it;
7. for a non-2xx response in this intermediate task, return a generic status-preserving error without consuming an unbounded body; Task 10 adds bounded diagnostic parsing;
8. close the upstream response according to httpx ownership rules while keeping the pooled client open.

- [ ] **Step 4: Add core Responses route dispatch and disabled-adapter semantics**

Intercept exactly `POST /openai/v1/responses`, `POST /openai/responses`, and
`POST /v1/responses`. Reject unsupported methods and `responses/*` operations at both prefixes with
clear `405`/`501` errors rather than sending them to Anthropic. When
`responses_to_chat.enabled=false`, directly proxy `/responses` to the configured OpenAI upstream
without protocol conversion; add tests for both root and `/openai` entries. Do not alter other root
`v1/*` behavior yet.

- [ ] **Step 5: Run and commit the non-streaming integration**

```bash
.venv/bin/python -m unittest tests.test_proxy.NonStreamingAdapterIntegrationTests -v
git add proxy.py tests/test_proxy.py
git commit -m "feat: adapt non-streaming Responses requests"
```

Expected: all Task 8 tests pass.

## Task 9: Integrate Streaming with Backpressure and Cancellation Safety

**Files:**
- Modify: `proxy.py` adapter handler
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write a direct-ASGI streaming test harness**

Do not use `httpx.ASGITransport` for timing or cancellation assertions: httpx 0.28.1 buffers ASGI
response body frames. Add `run_asgi_exchange(app, scope, receive, send)` helpers that invoke the
app directly, record each `http.response.start`/`http.response.body` frame, and expose gates so a
test can pause the fake upstream after its first Chat SSE chunk.

- [ ] **Step 2: Write failing stream lifecycle tests**

Use an `httpx.AsyncByteStream` fake and direct ASGI calls to assert:

- both Responses entry paths return `text/event-stream`;
- the first downstream body frame with `more_body=True` arrives while the fake upstream's final chunk is still gated;
- split Chat chunks become the canonical typed Responses fixture;
- cancelling the running ASGI task while gated calls upstream `aclose()` exactly once;
- normal completion and translator failure also call `aclose()` exactly once;
- no upstream response is closed before the streaming generator begins iterating it.

- [ ] **Step 3: Run the lifecycle tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.StreamingAdapterIntegrationTests -v
```

Expected: FAIL because the handler does not yet stream through the translator.

- [ ] **Step 4: Implement the stream owner and cleanup contract**

Open the upstream response before creating `StreamingResponse`, validate its HTTP status, and
return the Task 8 generic status-preserving JSON error without reading the body for non-2xx status;
Task 10 replaces this with bounded normalized diagnostics. Only after a 2xx status may the handler
select SSE media type and
return a generator whose own body is:

```python
async def translated_body() -> AsyncIterator[bytes]:
    try:
        async for chunk in upstream_resp.aiter_bytes():
            ...
    finally:
        await close_once()
```

Create one request-scoped async `close_once()` owner with a closed flag and lock. Both the generator
`finally` and `BackgroundTask` call this owner; only it may invoke the underlying response
`aclose()`. Never wrap the outer handler return in a `finally` that closes the response before
Starlette starts body iteration.

- [ ] **Step 5: Run and commit streaming integration**

```bash
.venv/bin/python -m unittest tests.test_proxy.StreamingAdapterIntegrationTests tests.test_proxy.ResponsesStreamTests -v
git add proxy.py tests/test_proxy.py
git commit -m "feat: stream Responses events with safe cleanup"
```

## Task 10: Bound Upstream Errors and Implement One Safe Compatibility Retry

**Files:**
- Modify: `proxy.py` adapter error/retry section
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing bounded-error tests**

Define `MAX_UPSTREAM_ERROR_BODY_BYTES = 64 * 1024`. Test JSON errors for status `400` and `422`
and assert preservation of `error.type`, `error.code`, `error.param`, message, and HTTP status. Test
a larger non-JSON streaming error body and assert only the first 64 KiB is read, the summary is
marked truncated, the response closes, and canary Authorization/X-Api-Key/prompt values do not
appear. Add 401/403/429/5xx and timeout cases with no retry. For a client request with `stream=true`,
assert an upstream non-2xx response produces an ordinary non-2xx JSON ASGI response start and never
a `200 text/event-stream` start.

- [ ] **Step 2: Write table-driven retry tests**

For each optional field `verbosity`, `reasoning_effort`, `parallel_tool_calls`, `stream_options`,
`store`, and `prompt_cache_key`, and for both 400 and 422:

- return a structured `error.param` match on the first response and success on the second;
- assert exactly two POSTs, the first response is closed, and only the named field is removed;
- assert messages/tools/model and all unrelated optional fields are byte-for-byte equivalent after JSON decoding;
- assert a second rejection is returned without a third request.

Also allow only tightly anchored, field-whitelisted message patterns when `error.param` is absent;
test that arbitrary substring mentions do not trigger retry. A stream-requested HTTP 400/422 may be
retried before any successful SSE response starts; invalid JSON, disconnects, or any failure after
the first valid stream payload must never retry.

- [ ] **Step 3: Implement bounded reads, normalized errors, and retry**

Add `read_bounded_response_body`, `normalize_openai_error`,
`unsupported_optional_field_from_error`, and `send_chat_request_with_optional_retry`. Incrementally
read at most 64 KiB plus one sentinel byte, always close the rejected response, and retry only once
when the config switch is true and the matched field is in the exact six-field allowlist. All Chat
requests, including client `stream=false`, must use
`client.send(client.build_request(...), stream=True)`; only a successful non-stream body may then be
fully read. Add a non-stream client test whose upstream returns an oversized chunked error and prove
the producer is stopped after the 64 KiB limit rather than fully consumed. Never call
`Response.aread()` on an untrusted error body. When the retry switch is false, return the first
normalized error without retry.

- [ ] **Step 4: Run and commit error handling**

```bash
.venv/bin/python -m unittest tests.test_proxy.AdapterErrorTests tests.test_proxy.CompatibilityRetryTests -v
git add proxy.py tests/test_proxy.py
git commit -m "feat: bound adapter errors and compatibility retry"
```

## Task 11: Normalize Routes, Codex Model Discovery, and Runtime Compat Flags

**Files:**
- Modify: `proxy.py` route and normalization sections
- Modify: `tests/test_proxy.py`
- Create: `tests/fixtures/codex_models_response.json`

- [ ] **Step 1: Save and test the exact Codex discovery envelope**

Create the sanitized fixture as exactly:

```json
{"models":[]}
```

This is the valid minimal envelope observed for Codex 0.144.6. When a Codex-marked discovery
request receives a standard OpenAI `{object:"list",data:[...]}` payload, return this exact empty
envelope: the explicitly configured Codex model remains usable, while unvalidated OpenAI list items
are not misrepresented as Codex model metadata. Preserve an upstream payload that already has a
top-level `models` list. Lock this behavior with the installed-CLI acceptance test in Task 15.

- [ ] **Step 2: Write failing route/path tests**

Cover:

- `/v1/messages` reaches an Anthropic base ending in `/v1` without duplicated `/v1`;
- base URLs with and without a trailing `/v1` both retain exactly one intended API version segment;
- `/anthropic/messages` remains available and now applies runtime Anthropic normalization;
- `/v1/chat/completions`, `/openai/chat/completions`, and `/openai/v1/chat/completions` all reach exactly one upstream `/v1/chat/completions`;
- all three direct Chat paths with `stream=true` preserve raw upstream SSE bytes, content type, allowed response headers, OpenAI model mapping, first-frame backpressure, and cancellation-driven close using the direct-ASGI harness;
- ordinary `/v1/models` remains Anthropic;
- root `/v1/models` with `client_version=0.144.6`, `originator: codex_exec`, or a Codex User-Agent uses OpenAI behavior;
- `/openai/v1/models` always uses OpenAI and Codex-marked requests get the exact fixture envelope;
- `compat.openai` and `compat.anthropic` injection flags control shape normalization rather than `DEFAULT_CONFIG`.

- [ ] **Step 3: Implement canonical paths and model detection**

Use the `canonical_api_path` and `build_upstream_url` helpers from Task 8 for every protocol route.
Add `is_codex_request` and `normalize_codex_models_response`. Route only explicit OpenAI endpoints
away from the existing Anthropic fallback. Pass runtime `cfg.data["compat"][protocol]` into both
shape-normalization functions. Keep ordinary OpenAI Chat streaming as byte-for-byte passthrough and
reuse the Task 9 `close_once()` owner without applying the Responses SSE translator.

- [ ] **Step 4: Run and commit route normalization**

```bash
.venv/bin/python -m unittest tests.test_proxy.RouteNormalizationTests -v
git add proxy.py tests/test_proxy.py tests/fixtures/codex_models_response.json
git commit -m "fix: normalize protocol routes and Codex discovery"
```

## Task 12: Protect Anthropic Messages, Batch, Count-Tokens, and Streams

**Files:**
- Modify: `proxy.py` Anthropic proxy path
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing Anthropic end-to-end regressions**

Cover:

- `/v1/messages` and `/anthropic/messages` request/response normalization;
- `/v1/messages/batches` nested request model mapping;
- batch result GET streaming passthrough;
- Anthropic Messages SSE bytes, content type, and response headers remain unchanged;
- direct-ASGI cancellation closes the upstream Anthropic stream;
- count-tokens local fallback occurs only for 404/405/501, `ConnectError`, and `ConnectTimeout`;
- 401/403/429/5xx and `ReadTimeout` are preserved as explicit errors rather than local estimates;
- disabled `count_tokens_fallback` preserves unsupported-endpoint and connection failures.

- [ ] **Step 2: Run regressions and verify failures**

```bash
.venv/bin/python -m unittest tests.test_proxy.AnthropicRegressionTests -v
```

- [ ] **Step 3: Narrow count-token fallback and preserve stream ownership**

Restrict connection fallback to connect-time exceptions, use canonical URL joining, and keep raw
Anthropic SSE passthrough. Apply runtime compat config consistently. Reuse the stream-owned cleanup
pattern from Task 9 without translating Anthropic bytes.

- [ ] **Step 4: Run and commit Anthropic protection**

```bash
.venv/bin/python -m unittest tests.test_proxy.AnthropicRegressionTests -v
git add proxy.py tests/test_proxy.py
git commit -m "fix: preserve Anthropic proxy behavior"
```

## Task 13: Add Safe Health Data and Operational Logging

**Files:**
- Modify: `proxy.py` app factory and request handlers
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing health and log-capture tests**

Use unique canaries for upstream URL userinfo/query, local/upstream keys, prompt, image URL, and tool
output. Assert none appears in `/healthz`, normalized errors, or captured logs. Assert health exposes
only adapter enabled, TLS verification, outbound proxy enabled booleans, and numeric timeout/pool/body
limit values—not full upstream or proxy URLs. Assert each request log includes request ID, method,
local route, protocol, upstream status or exception category, and elapsed milliseconds. Assert an
unsafe incoming request ID is replaced and TLS-disabled startup emits one warning.

- [ ] **Step 2: Implement safe request IDs, health, and logs**

Use `logging.getLogger("local_proxy")` and `time.monotonic()`. Accept only bounded visible-ASCII
`x-request-id` values or generate one. Log identifiers and warning codes, never bodies or auth
headers. Redact/omit URL userinfo, query, and fragments. Add adapter and non-sensitive pool settings
to health. Emit the TLS warning from app startup. For streaming requests, record completion status,
elapsed time, cancellation, and translator/iterator exception category inside the stream owner's
generator lifecycle; do not log a false completion when the handler merely returns
`StreamingResponse`.

- [ ] **Step 3: Run all integration/regression tests**

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Expected: all unit, streaming, integration, security, and Anthropic regression tests pass, with no
unclosed-client warnings.

- [ ] **Step 4: Commit observability hardening**

```bash
git add proxy.py tests/test_proxy.py
git commit -m "feat: add safe proxy health and logging"
```

## Task 14: Update Runtime Configuration and Documentation

**Files:**
- Modify: `config.example.yaml:1-52`
- Modify: `config.yaml` (ignored local file; do not force-add)
- Modify: `README.md:1-368`
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Write failing configuration-file tests**

Load `config.example.yaml` through `ProxyConfig.load()` and assert it validates, enables the adapter, and contains both identity mappings. Load local `config.yaml` only when present and assert the same two mappings without asserting local secrets or URLs.

- [ ] **Step 2: Run config-file tests and verify failure**

```bash
.venv/bin/python -m unittest tests.test_proxy.ConfigFileTests -v
```

Expected: FAIL because the YAML files do not yet contain the adapter/default mapping configuration.

- [ ] **Step 3: Update `config.example.yaml` and local `config.yaml`**

Add all approved keys and Chinese comments from design section 10. Set:

```yaml
model_map:
  openai:
    gpt-5.5: gpt-5.5
    gpt-5.4: gpt-5.4
```

Do not change the user's upstream URLs, API keys, listen address, or local auth keys in ignored `config.yaml`; only merge the new non-secret defaults and identity mappings.

- [ ] **Step 4: Rewrite README sections around the actual supported flows**

Document this Codex configuration:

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

Explain that `OPENAI_API_KEY` contains the local proxy key, while `upstreams.openai.api_key` can hold the real third-party key. Include:

- protocol flow diagram in text;
- `gpt-5.5/gpt-5.4` identity test mapping and a non-GPT upstream mapping example;
- non-stream and stream `/openai/v1/responses` curl commands;
- function/custom/tool-search support;
- hosted tool, stateful continuation, file-ID image, background, WebSocket, and compaction limits;
- reasoning effort mapping/deletion;
- optional compatibility retry semantics;
- `responses_to_chat.enabled=false` direct-Responses passthrough semantics and all three `pass_*`/stream-options switches;
- `/v1/models` ambiguity and recommended `/openai/v1` base URL;
- Codex-marked standard OpenAI model lists becoming the deliberately minimal `{models:[]}` discovery envelope;
- TLS, localhost binding, auth, body limit, timeout, and logging production guidance;
- updated non-sensitive `/healthz` example with no upstream/proxy URLs or credentials.

Keep the Claude Code/Anthropic setup, but correct route descriptions if tests demonstrated the previous `/v1` duplication bug.

- [ ] **Step 5: Run config and full tests**

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Expected: all pass.

- [ ] **Step 6: Commit tracked configuration and docs**

```bash
git add config.example.yaml README.md tests/test_proxy.py
git commit -m "docs: configure Codex with chat-only upstreams"
```

Do not add ignored `config.yaml` to git. Mention its local update in the final handoff.

## Task 15: Build Reproducible Codex CLI Acceptance and Perform Final Verification

**Files:**
- Create: `tests/codex_cli_acceptance.py`
- Modify if a failing acceptance test requires a fix: `proxy.py`, `tests/test_proxy.py`, fixtures, `README.md`, `config.example.yaml`

Use @superpowers:systematic-debugging for any failure and
@superpowers:verification-before-completion before making completion claims.

- [ ] **Step 1: Write the loopback acceptance harness**

Implement `tests/codex_cli_acceptance.py` using only the standard library plus project runtime
dependencies. It must:

1. check `codex --version` and require `codex-cli 0.144.6`; missing or mismatched versions must exit non-zero with a clear error and must never count as a successful skip in final verification;
2. create one `TemporaryDirectory` containing an empty Git repository/work directory, temporary
   Codex config, proxy config, output file, and captured fake-upstream requests;
3. bind the fake Chat server and proxy to separate `127.0.0.1:0` sockets, capture the assigned
   ports, and pass already-bound sockets to uvicorn so there is no port race;
4. start both servers as supervised asyncio tasks, poll `/healthz` with a bounded 10-second
   readiness deadline, and fail with captured task exceptions if either exits;
5. run Codex with `asyncio.create_subprocess_exec` and a 30-second timeout, a subprocess-only
   `CODEX_HOME` pointing to the temporary directory, dummy `OPENAI_API_KEY`, and an environment
   copied from the parent except for those two explicit overrides;
6. always terminate/wait for the Codex subprocess and shut down both servers in `finally`, even on
   assertion failure or timeout.

Write the temporary Codex config with:

```toml
model = "gpt-5.5"
model_provider = "local-chat-proxy"
model_reasoning_effort = "xhigh"
approval_policy = "never"
sandbox_mode = "read-only"

[model_providers.local-chat-proxy]
name = "Local Acceptance Proxy"
base_url = "http://127.0.0.1:<assigned-proxy-port>/openai/v1"
env_key = "OPENAI_API_KEY"
wire_api = "responses"
```

Invoke the exact command shape:

```text
codex exec --strict-config --ignore-rules --ephemeral --sandbox read-only \
  --skip-git-repo-check --color never --output-last-message <output-file> \
  --cd <temporary-workdir> <prompt>
```

Do not pass `--ignore-user-config`: in Codex 0.144.6 that would also ignore the harness's temporary
`CODEX_HOME/config.toml`. Because the subprocess `CODEX_HOME` is an isolated temporary directory,
no real user config is inherited or modified.

- [ ] **Step 2: Implement and run the text scenario**

The fake server returns a standard OpenAI `{object:"list",data:[...]}` model list for discovery and
the canonical Chat text stream for `/v1/chat/completions`; successful Codex startup proves the proxy
converted discovery to `tests/fixtures/codex_models_response.json`. It must reject any
`/v1/responses` request. Run prompt
`Reply with exactly: hello` and assert:

- exit code 0 before the 30-second deadline;
- output-last-message is exactly `hello` after trimming one terminal newline;
- captured Chat request has mapped model, `reasoning_effort=xhigh`, Chat messages, and `stream=true`;
- a direct preflight request through the proxy returns the exact Codex-safe top-level `models` fixture, and Codex then completes discovery without a decode error;
- captured traffic separately contains Codex's own models GET with `client_version=0.144.6`;
- stdout/stderr contain no credential canaries.

Run:

```bash
.venv/bin/python tests/codex_cli_acceptance.py --scenario text
```

- [ ] **Step 3: Implement and run the two-turn tool scenario**

On the first Chat request, inspect the advertised Chat tools. Prefer an `exec_command` function and
call it with `{"cmd":"pwd"}`. If Codex 0.144.6 advertises the custom code-mode `exec` wrapper
instead, call its `{input:string}` wrapper with the minimal code that invokes `exec_command` for
`pwd` and emits its output. Fail clearly if neither expected safe execution tool exists. Codex runs
under `approval_policy="never"` and `sandbox_mode="read-only"`.
On the second request, assert the assistant `tool_calls[0].id` matches the following tool message's
`tool_call_id`, the tool result names the temporary work directory, and the complete prior history
was replayed. Then emit final text `tool complete`.

Assert exit code 0, output-last-message `tool complete`, exactly two Chat POSTs, no Responses POST at
the fake upstream, and stable IDs across the Responses/Chat round trip.

Run:

```bash
.venv/bin/python tests/codex_cli_acceptance.py --scenario tool
```

- [ ] **Step 4: Run syntax, full tests, and repeated resource checks**

```bash
.venv/bin/python -m py_compile proxy.py tests/test_proxy.py tests/codex_cli_acceptance.py
.venv/bin/python -m unittest discover -s tests -v
for run in 1 2 3; do .venv/bin/python -m unittest tests.test_proxy.ResourceBehaviorTests -v || exit 1; done
git diff --check
```

Before running the command, add `ResourceBehaviorTests` using the production `ClientPool` with its
Task 2 client factory and a mock transport—not `RecordingPool`. It must issue at least 50 concurrent
in-memory adapter requests through one pool, verify every response, verify clients are reused by
pool key, cancel at least one stream, and close the pool. Run the class once immediately after
writing it; if it exposes a resource defect, retain the failing test, make the narrow production
fix, and rerun before the three repetitions. All repetitions must pass without unclosed-client
warnings.

- [ ] **Step 5: Commit the acceptance harness**

```bash
git add tests/codex_cli_acceptance.py tests/test_proxy.py
git commit -m "test: verify Codex CLI adapter end to end"
```

If acceptance exposed a product defect, first add the narrow regression test, then stage only the
exact files changed for that defect and make a separate `fix:` commit. Never use broad
`git add tests`.

- [ ] **Step 6: Inspect the complete implementation range**

```bash
git status --short
git diff --stat <BASELINE_SHA>..HEAD
git log --oneline --decorate <BASELINE_SHA>..HEAD
```

Expected: every file in the range belongs to this feature; ignored `config.yaml` may be locally
updated but is absent from git status. Review the exact staged diff before every final commit.

- [ ] **Step 7: Perform final verification immediately before handoff**

```bash
.venv/bin/python -m py_compile proxy.py tests/test_proxy.py tests/codex_cli_acceptance.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/codex_cli_acceptance.py --scenario text
.venv/bin/python tests/codex_cli_acceptance.py --scenario tool
git diff --check
git status --short --branch
```

Record the exact automated test count, both Codex CLI acceptance results, concurrency repetitions,
and any ignored local `config.yaml` update in the final response.
