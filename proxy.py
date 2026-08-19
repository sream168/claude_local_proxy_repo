from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qsl, urlsplit

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

MAX_UPSTREAM_ERROR_BODY_BYTES = 64 * 1024
OPTIONAL_CHAT_COMPAT_FIELDS = frozenset(
    {
        "verbosity",
        "reasoning_effort",
        "parallel_tool_calls",
        "stream_options",
        "store",
        "prompt_cache_key",
    }
)
LOGGER = logging.getLogger("local_proxy")

DEFAULT_CONFIG: dict[str, Any] = {
    "listen_host": "127.0.0.1",
    "listen_port": 4000,
    "timeout_seconds": 600,
    "max_request_body_bytes": 32 * 1024 * 1024,
    "allow_insecure_upstream_tls": True,
    "http_client": {
        "connect_timeout_seconds": 10,
        "read_timeout_seconds": None,
        "write_timeout_seconds": 60,
        "pool_timeout_seconds": 10,
        "max_connections": 100,
        "max_keepalive_connections": 20,
        "keepalive_expiry_seconds": 30,
    },
    # 出站代理：本地代理 -> 第三方上游 这一跳是否走 http(s) 代理
    # enabled=false 或未配置 url 时，行为与旧版本一致（直连）
    "outbound_proxy": {
        "enabled": False,
        "url": "",              # 全局默认，如 http://127.0.0.1:7890
        "openai_url": "",       # 分协议覆盖；留空则回退到全局 url
        "anthropic_url": "",
        "trust_env": False,     # true 时读取 HTTP(S)_PROXY / NO_PROXY 环境变量
    },
    "upstreams": {
        "openai": {
            "base_url": "https://third-party.example.com/openai/v1",
            "api_key": "",
        },
        "anthropic": {
            "base_url": "https://third-party.example.com/anthropic/v1",
            "api_key": "",
        },
    },
    "local_auth": {
        "enabled": True,
        "api_keys": ["local-dev-token"],
        "accept_bearer": True,
        "accept_x_api_key": True,
    },
    "model_map": {
        "openai": {
            "gpt-5.5": "gpt-5.5",
            "gpt-5.4": "gpt-5.4",
        },
        "anthropic": {},
    },
    "compat": {
        "openai": {
            "inject_empty_usage": True,
            "inject_empty_system_fingerprint": True,
            "default_chat_completion_object": "chat.completion",
            "default_chunk_object": "chat.completion.chunk",
            "default_list_object": "list",
            "default_response_object": "response",
            "responses_to_chat": {
                "enabled": True,
                "chat_completions_path": "chat/completions",
                "reasoning_effort_map": {
                    "xhigh": "xhigh",
                    "high": "high",
                },
                "retry_without_unsupported_optional_fields": True,
                "send_stream_options": False,
                "pass_store": False,
                "pass_prompt_cache_key": False,
            },
        },
        "anthropic": {
            "default_message_type": "message",
            "default_role": "assistant",
            "default_stop_reason": "end_turn",
            "inject_empty_usage": True,
            "inject_missing_content_as_text": True,
            "count_tokens_fallback": True,
        },
    },
}


@dataclass
class ProxyConfig:
    data: dict[str, Any] = field(default_factory=lambda: deepcopy(DEFAULT_CONFIG))

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ProxyConfig":
        data = deepcopy(DEFAULT_CONFIG)
        config_path = Path(path)
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as f:
                user_cfg = yaml.safe_load(f) or {}
            data = deep_merge(data, user_cfg)
        return cls(data=data)

    @property
    def listen_host(self) -> str:
        return str(self.data["listen_host"])

    @property
    def listen_port(self) -> int:
        return int(self.data["listen_port"])

    @property
    def timeout_seconds(self) -> int:
        return int(self.data["timeout_seconds"])

    @property
    def max_request_body_bytes(self) -> int:
        return int(self.data["max_request_body_bytes"])

    @property
    def responses_to_chat(self) -> dict[str, Any]:
        return self.data["compat"]["openai"]["responses_to_chat"]

    @property
    def httpx_timeout(self) -> httpx.Timeout:
        client_cfg = self.data["http_client"]
        read_timeout = client_cfg["read_timeout_seconds"]
        if read_timeout is None:
            read_timeout = self.timeout_seconds
        return httpx.Timeout(
            connect=float(client_cfg["connect_timeout_seconds"]),
            read=float(read_timeout),
            write=float(client_cfg["write_timeout_seconds"]),
            pool=float(client_cfg["pool_timeout_seconds"]),
        )

    @property
    def httpx_limits(self) -> httpx.Limits:
        client_cfg = self.data["http_client"]
        return httpx.Limits(
            max_connections=int(client_cfg["max_connections"]),
            max_keepalive_connections=int(client_cfg["max_keepalive_connections"]),
            keepalive_expiry=float(client_cfg["keepalive_expiry_seconds"]),
        )

    @property
    def verify_tls(self) -> bool:
        return not bool(self.data.get("allow_insecure_upstream_tls", False))

    def outbound_proxy_for(self, protocol: str) -> Optional[str]:
        """返回某协议出站使用的代理 URL；未启用或未配置时返回 None。"""
        cfg = self.data.get("outbound_proxy") or {}
        if not cfg.get("enabled", False):
            return None
        per_proto = str(cfg.get(f"{protocol}_url", "") or "").strip()
        if per_proto:
            return per_proto
        global_url = str(cfg.get("url", "") or "").strip()
        return global_url or None

    @property
    def trust_env(self) -> bool:
        cfg = self.data.get("outbound_proxy") or {}
        return bool(cfg.get("trust_env", False))

    def validate(self) -> None:
        if not isinstance(self.data, dict):
            raise ValueError("config root must be a mapping")

        for protocol in ("openai", "anthropic"):
            upstream = (self.data.get("upstreams") or {}).get(protocol)
            if not isinstance(upstream, dict):
                raise ValueError(f"upstreams.{protocol} must be a mapping")
            base_url = upstream.get("base_url")
            parsed = urlsplit(base_url if isinstance(base_url, str) else "")
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"upstreams.{protocol}.base_url must be an http(s) URL with a host")

        model_maps = self.data.get("model_map")
        if not isinstance(model_maps, dict):
            raise ValueError("model_map must be a mapping")
        for protocol in ("openai", "anthropic"):
            mapping = model_maps.get(protocol)
            if not isinstance(mapping, dict):
                raise ValueError(f"model_map.{protocol} must be a mapping")
            if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in mapping.items()):
                raise ValueError(f"model_map.{protocol} keys and values must be non-empty strings")

        max_body = self.data.get("max_request_body_bytes")
        self._validate_positive_number(max_body, "max_request_body_bytes", integer=True)
        self._validate_positive_number(self.data.get("timeout_seconds"), "timeout_seconds")

        client_cfg = self.data.get("http_client")
        if not isinstance(client_cfg, dict):
            raise ValueError("http_client must be a mapping")
        for name in (
            "connect_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
            "keepalive_expiry_seconds",
        ):
            self._validate_positive_number(client_cfg.get(name), f"http_client.{name}")
        if client_cfg.get("read_timeout_seconds") is not None:
            self._validate_positive_number(
                client_cfg.get("read_timeout_seconds"),
                "http_client.read_timeout_seconds",
            )
        for name in ("max_connections", "max_keepalive_connections"):
            self._validate_positive_number(client_cfg.get(name), f"http_client.{name}", integer=True)
        if client_cfg["max_keepalive_connections"] > client_cfg["max_connections"]:
            raise ValueError("http_client.max_keepalive_connections cannot exceed max_connections")

        compat = ((self.data.get("compat") or {}).get("openai") or {}).get("responses_to_chat")
        if not isinstance(compat, dict):
            raise ValueError("compat.openai.responses_to_chat must be a mapping")
        for name in (
            "enabled",
            "retry_without_unsupported_optional_fields",
            "send_stream_options",
            "pass_store",
            "pass_prompt_cache_key",
        ):
            if not isinstance(compat.get(name), bool):
                raise ValueError(f"compat.openai.responses_to_chat.{name} must be a boolean")

        endpoint = compat.get("chat_completions_path")
        endpoint_parts = urlsplit(endpoint if isinstance(endpoint, str) else "")
        endpoint_segments = endpoint_parts.path.split("/")
        if (
            not isinstance(endpoint, str)
            or not endpoint.strip()
            or endpoint.startswith("/")
            or endpoint_parts.scheme
            or endpoint_parts.netloc
            or endpoint_parts.query
            or endpoint_parts.fragment
            or ".." in endpoint_segments
        ):
            raise ValueError("compat.openai.responses_to_chat.chat_completions_path must be a safe relative path")

        effort_map = compat.get("reasoning_effort_map")
        allowed_efforts = {"none", "minimal", "low", "medium", "high", "xhigh"}
        if not isinstance(effort_map, dict) or any(
            not isinstance(source, str)
            or source not in allowed_efforts
            or (target is not None and (not isinstance(target, str) or target not in allowed_efforts))
            for source, target in (effort_map.items() if isinstance(effort_map, dict) else ())
        ):
            raise ValueError(
                "compat.openai.responses_to_chat.reasoning_effort_map contains an unsupported effort"
            )

        local_auth = self.data.get("local_auth")
        if not isinstance(local_auth, dict):
            raise ValueError("local_auth must be a mapping")
        if not isinstance(local_auth.get("enabled"), bool):
            raise ValueError("local_auth.enabled must be a boolean")
        api_keys = local_auth.get("api_keys")
        if not isinstance(api_keys, list):
            raise ValueError("local_auth.api_keys must be a list")
        if local_auth["enabled"] and not any(isinstance(key, str) and key.strip() for key in api_keys):
            raise ValueError("local_auth.api_keys must contain at least one non-empty key when enabled")

    @staticmethod
    def _validate_positive_number(value: Any, name: str, *, integer: bool = False) -> None:
        expected = int if integer else (int, float)
        if isinstance(value, bool) or not isinstance(value, expected) or value <= 0:
            kind = "positive integer" if integer else "positive number"
            raise ValueError(f"{name} must be a {kind}")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def map_model(model: Optional[str], model_map: dict[str, str]) -> Optional[str]:
    if not model:
        return model
    return model_map.get(model, model)


def get_incoming_auth(request: Request) -> tuple[Optional[str], Optional[str]]:
    return request.headers.get("authorization"), request.headers.get("x-api-key")


def pick_upstream_key(request: Request, configured_key: str) -> tuple[Optional[str], Optional[str]]:
    incoming_auth, incoming_x_api_key = get_incoming_auth(request)
    if configured_key and configured_key.strip():
        token = configured_key.strip()
        return f"Bearer {token}", token
    return incoming_auth, incoming_x_api_key


def require_local_auth(request: Request, cfg: ProxyConfig) -> None:
    local_auth = cfg.data.get("local_auth", {})
    if not local_auth.get("enabled", False):
        return

    valid_keys = [str(x).strip() for x in (local_auth.get("api_keys", []) or []) if str(x).strip()]
    if not valid_keys:
        raise HTTPException(status_code=500, detail="local_auth.enabled=true but no local_auth.api_keys configured")

    auth_header = request.headers.get("authorization", "")
    x_api_key = request.headers.get("x-api-key", "")

    presented: Optional[str] = None
    if local_auth.get("accept_bearer", True) and auth_header.lower().startswith("bearer "):
        presented = auth_header[7:].strip()
    if not presented and local_auth.get("accept_x_api_key", True) and x_api_key:
        presented = x_api_key.strip()

    if not presented or not any(secrets.compare_digest(presented, key) for key in valid_keys):
        raise HTTPException(status_code=401, detail="invalid local proxy api key")


def safe_request_id(request: Request) -> str:
    cached = getattr(request.state, "proxy_request_id", None)
    if isinstance(cached, str):
        return cached
    candidate = request.headers.get("x-request-id", "")
    if (
        1 <= len(candidate) <= 128
        and all(33 <= ord(character) <= 126 for character in candidate)
    ):
        request_id = candidate
    else:
        request_id = f"req_{secrets.token_hex(12)}"
    request.state.proxy_request_id = request_id
    return request_id


@dataclass
class ProxyRequestLog:
    request_id: str
    method: str
    route: str
    protocol: str
    started_at: float = field(default_factory=time.monotonic)
    emitted: bool = False

    def emit(
        self,
        status_code: int,
        *,
        outcome: str,
        exception_category: Optional[str] = None,
    ) -> None:
        if self.emitted:
            return
        self.emitted = True
        elapsed_ms = max(0.0, (time.monotonic() - self.started_at) * 1000)
        LOGGER.info(
            "request_id=%s method=%s route=%s protocol=%s status=%s outcome=%s exception=%s elapsed_ms=%.3f",
            self.request_id,
            self.method,
            self.route,
            self.protocol,
            status_code,
            outcome,
            exception_category or "none",
            elapsed_ms,
        )


async def observe_proxy_request(
    request: Request,
    protocol: str,
    operation: Callable[[], Any],
) -> Response:
    context = ProxyRequestLog(
        request_id=safe_request_id(request),
        method=request.method,
        route=request.url.path[:512],
        protocol=protocol,
    )
    try:
        response = await operation()
    except HTTPException as exc:
        cause = exc.__cause__
        exception_category = type(cause).__name__ if cause is not None else type(exc).__name__
        context.emit(
            exc.status_code,
            outcome="failed",
            exception_category=exception_category,
        )
        raise
    except asyncio.CancelledError:
        context.emit(499, outcome="cancelled", exception_category="CancelledError")
        raise
    except Exception as exc:
        context.emit(500, outcome="failed", exception_category=type(exc).__name__)
        raise

    response.headers.setdefault("x-request-id", context.request_id)
    marked_exception = getattr(request.state, "proxy_exception_category", None)
    if isinstance(response, StreamingResponse):
        original_body = response.body_iterator

        async def observed_body():
            outcome = "completed"
            exception_category = marked_exception
            try:
                async for chunk in original_body:
                    yield chunk
            except asyncio.CancelledError:
                outcome = "cancelled"
                exception_category = "CancelledError"
                raise
            except Exception as exc:
                outcome = "failed"
                exception_category = type(exc).__name__
                raise
            finally:
                stream_exception = getattr(request.state, "proxy_stream_exception", None)
                if stream_exception and outcome == "completed":
                    outcome = "failed"
                    exception_category = str(stream_exception)
                context.emit(
                    response.status_code,
                    outcome=outcome,
                    exception_category=exception_category,
                )

        response.body_iterator = observed_body()
        return response

    outcome = "failed" if response.status_code >= 400 or marked_exception else "completed"
    context.emit(
        response.status_code,
        outcome=outcome,
        exception_category=marked_exception,
    )
    return response


HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def hop_by_hop_header_names(headers: Any) -> set[str]:
    blocked = set(HOP_BY_HOP_HEADERS)
    if hasattr(headers, "getlist"):
        connection_values = headers.getlist("connection")
    elif hasattr(headers, "get_list"):
        connection_values = headers.get_list("connection")
    else:
        value = headers.get("connection", "") if hasattr(headers, "get") else ""
        connection_values = [value] if value else []
    for value in connection_values:
        blocked.update(token.strip().lower() for token in value.split(",") if token.strip())
    return blocked


def filter_headers_for_upstream(request: Request, auth_header: Optional[str], x_api_key: Optional[str]) -> dict[str, str]:
    passthrough: dict[str, str] = {}
    blocked = hop_by_hop_header_names(request.headers) | {
        "host",
        "content-length",
        "accept-encoding",
        "x-request-id",
    }
    for k, v in request.headers.items():
        lk = k.lower()
        if lk in blocked:
            continue
        if lk in {"authorization", "x-api-key"}:
            continue
        passthrough[k] = v

    if auth_header:
        passthrough["Authorization"] = auth_header
    if x_api_key:
        passthrough["X-Api-Key"] = x_api_key
    passthrough["x-request-id"] = safe_request_id(request)
    return passthrough


def try_json(response: httpx.Response) -> Optional[Any]:
    try:
        return response.json()
    except Exception:
        return None


def normalize_anthropic_content(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return [{"type": "text", "text": ""}]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        normalized: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    item.setdefault("text", "")
                normalized.append(item)
            else:
                normalized.append({"type": "text", "text": str(item)})
        return normalized or [{"type": "text", "text": ""}]
    return [{"type": "text", "text": str(content)}]


def ensure_openai_response_shape(
    payload: Any,
    *,
    streamed: bool,
    model_fallback: Optional[str] = None,
    compat: Optional[dict[str, Any]] = None,
) -> Any:
    if not isinstance(payload, dict):
        return payload

    if compat is None:
        compat = DEFAULT_CONFIG["compat"]["openai"]

    if streamed:
        # stream 分支实际由上游原样透传，这里不会被调用；保留接口签名以防误用。
        return payload

    if not payload.get("object"):
        if "choices" in payload:
            payload["object"] = compat["default_chat_completion_object"]
        elif "data" in payload and isinstance(payload["data"], list):
            payload["object"] = compat["default_list_object"]
        elif {"output", "status"}.intersection(payload.keys()):
            payload["object"] = compat["default_response_object"]

    if payload.get("object") == "chat.completion":
        payload.setdefault("id", f"chatcmpl-proxy-{secrets.token_hex(8)}")
        payload.setdefault("created", 0)
        payload.setdefault("model", model_fallback)
        if compat.get("inject_empty_system_fingerprint", True):
            payload.setdefault("system_fingerprint", "")
        if compat.get("inject_empty_usage", True):
            payload.setdefault(
                "usage",
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            )
        choices = payload.setdefault("choices", [])
        for index, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            choice.setdefault("index", index)
            choice.setdefault("finish_reason", choice.get("finish_reason"))
            message = choice.setdefault("message", {})
            if isinstance(message, dict):
                message.setdefault("role", "assistant")
                message.setdefault("content", message.get("content", ""))
                message.setdefault("refusal", None)
                message.setdefault("annotations", [])
                message.setdefault("audio", None)
                message.setdefault("tool_calls", message.get("tool_calls") or [])

    if payload.get("object") == "response":
        payload.setdefault("id", f"resp-proxy-{secrets.token_hex(8)}")
        payload.setdefault("status", payload.get("status", "completed"))
        payload.setdefault("model", model_fallback)
        payload.setdefault("output", payload.get("output", []))
        payload.setdefault(
            "usage",
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        )

    if payload.get("object") == "list":
        payload.setdefault("data", [])

    return payload


def ensure_anthropic_message_shape(
    payload: Any,
    *,
    model_fallback: Optional[str] = None,
    compat: Optional[dict[str, Any]] = None,
) -> Any:
    if not isinstance(payload, dict):
        return payload

    if compat is None:
        compat = DEFAULT_CONFIG["compat"]["anthropic"]
    payload.setdefault("id", f"msg_proxy_{secrets.token_hex(8)}")
    payload.setdefault("type", compat["default_message_type"])
    payload.setdefault("role", compat["default_role"])
    payload.setdefault("model", model_fallback)
    if "content" in payload or compat.get("inject_missing_content_as_text", True):
        payload["content"] = normalize_anthropic_content(payload.get("content"))
    payload.setdefault("stop_reason", compat["default_stop_reason"])
    payload.setdefault("stop_sequence", None)
    if compat.get("inject_empty_usage", True):
        payload.setdefault("usage", {"input_tokens": 0, "output_tokens": 0})
    return payload


def estimate_anthropic_tokens(body: dict[str, Any]) -> int:
    text = json.dumps(body or {}, ensure_ascii=False)
    return max(1, len(text) // 4)


def extract_response_headers(headers: httpx.Headers) -> dict[str, str]:
    allowed: dict[str, str] = {}
    blocked = hop_by_hop_header_names(headers) | {
        "content-length",
        "content-encoding",
        "set-cookie",
    }
    for key, value in headers.items():
        lk = key.lower()
        if lk in blocked:
            continue
        allowed[key] = value
    return allowed


def build_upstream_error(response: httpx.Response) -> Response:
    payload = try_json(response)
    if payload is not None:
        return JSONResponse(payload, status_code=response.status_code, headers=extract_response_headers(response.headers))
    return Response(
        content=response.content,
        status_code=response.status_code,
        media_type=response.headers.get("content-type", "text/plain"),
        headers=extract_response_headers(response.headers),
    )


def validate_content_length(raw_headers: list[tuple[bytes, bytes]], limit: int) -> None:
    values = [value for name, value in raw_headers if name.lower() == b"content-length"]
    if not values:
        return
    if len(values) != 1:
        raise HTTPException(status_code=400, detail="invalid content-length header")
    try:
        value = values[0].decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="invalid content-length header") from exc
    if not value or any(character not in "0123456789" for character in value):
        raise HTTPException(status_code=400, detail="invalid content-length header")
    if int(value) > limit:
        raise HTTPException(status_code=413, detail="request body too large")


async def read_request_body(request: Request, cfg: ProxyConfig) -> tuple[Any, bytes | None]:
    if request.method not in {"POST", "PUT", "PATCH"}:
        return None, None

    validate_content_length(request.scope.get("headers", []), cfg.max_request_body_bytes)
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cfg.max_request_body_bytes:
            raise HTTPException(status_code=413, detail="request body too large")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        return None, None

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type or "text/json" in content_type:
        try:
            return json.loads(raw.decode("utf-8")), raw
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid json body: {exc}") from exc
    return None, raw


def canonical_api_path(path: str) -> str:
    clean = path.lstrip("/")
    return clean[3:] if clean.startswith("v1/") else clean


def build_upstream_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    clean = path.lstrip("/")
    if base.endswith("/v1") and clean.startswith("v1/"):
        clean = clean[3:]
    return f"{base}/{clean}"


def is_codex_request(request: Request) -> bool:
    if request.query_params.get("client_version"):
        return True
    originator = request.headers.get("originator", "")
    if originator.lower().startswith("codex"):
        return True
    return "codex" in request.headers.get("user-agent", "").lower()


def normalize_codex_models_response(payload: Any) -> Any:
    if isinstance(payload, dict) and isinstance(payload.get("models"), list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return {"models": []}
    return payload


class ClientPool:
    """按 (verify_tls, proxy_url, trust_env) 维度复用 httpx.AsyncClient。

    避免每次请求都握手建连；同时为不同协议允许走不同出站代理。
    """

    def __init__(
        self,
        cfg: ProxyConfig,
        client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
    ) -> None:
        self._cfg = cfg
        self._client_factory = client_factory
        self._clients: dict[tuple[bool, Optional[str], bool], httpx.AsyncClient] = {}

    def get(self, protocol: str) -> httpx.AsyncClient:
        proxy_url = self._cfg.outbound_proxy_for(protocol)
        key = (self._cfg.verify_tls, proxy_url, self._cfg.trust_env)
        client = self._clients.get(key)
        if client is None or client.is_closed:
            kwargs: dict[str, Any] = {
                "timeout": self._cfg.httpx_timeout,
                "limits": self._cfg.httpx_limits,
                "verify": self._cfg.verify_tls,
                "trust_env": self._cfg.trust_env,
            }
            if proxy_url:
                # 仅接受 http/https 代理；显式校验以便给出清晰错误
                scheme = proxy_url.split("://", 1)[0].lower() if "://" in proxy_url else ""
                if scheme not in {"http", "https"}:
                    raise HTTPException(
                        status_code=500,
                        detail=f"unsupported outbound_proxy scheme: {proxy_url!r}; only http/https are supported",
                    )
                kwargs["proxy"] = proxy_url
            client = self._client_factory(**kwargs)
            self._clients[key] = client
        return client

    async def aclose(self) -> None:
        for client in self._clients.values():
            try:
                await client.aclose()
            except Exception:
                pass
        self._clients.clear()


def apply_model_map(body: Any, model_map: dict[str, str]) -> Any:
    """对 Anthropic 请求 body 做模型名映射。

    覆盖：
    - 顶层 body["model"]（/v1/messages、/v1/messages/count_tokens 等）
    - body["requests"][*]["params"]["model"]（/v1/messages/batches 子请求）
    """
    if not isinstance(body, dict) or not model_map:
        return body
    if "model" in body:
        body["model"] = map_model(body.get("model"), model_map)
    requests = body.get("requests")
    if isinstance(requests, list):
        for item in requests:
            if not isinstance(item, dict):
                continue
            params = item.get("params")
            if isinstance(params, dict) and "model" in params:
                params["model"] = map_model(params.get("model"), model_map)
    return body


class AdapterError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        param: Optional[str] = None,
        status_code: int = 400,
    ) -> None:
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


def convert_message_content(content: Any, *, role: str, param: str) -> Any:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise AdapterError("message content must be a string or array", param=param)

    chat_parts: list[dict[str, Any]] = []
    has_image = False
    for index, part in enumerate(content):
        part_param = f"{param}[{index}]"
        if not isinstance(part, dict):
            raise AdapterError("message content part must be an object", param=part_param)
        part_type = part.get("type")
        if part_type in {"input_text", "output_text"}:
            text = part.get("text")
            if not isinstance(text, str):
                raise AdapterError("text content must be a string", param=f"{part_param}.text")
            chat_parts.append({"type": "text", "text": text})
            continue
        if part_type == "input_image":
            if role != "user":
                raise AdapterError("images are only supported in user messages", param=part_param)
            image_url = part.get("image_url")
            if not isinstance(image_url, str) or not image_url:
                raise AdapterError(
                    "file-ID-only images cannot be converted to Chat Completions",
                    param=f"{part_param}.image_url",
                )
            image: dict[str, Any] = {"url": image_url}
            detail = part.get("detail")
            if detail is not None:
                if not isinstance(detail, str):
                    raise AdapterError("image detail must be a string", param=f"{part_param}.detail")
                image["detail"] = detail
            chat_parts.append({"type": "image_url", "image_url": image})
            has_image = True
            continue
        raise AdapterError("unsupported message content type", param=f"{part_param}.type")

    if not has_image:
        return "".join(part["text"] for part in chat_parts)
    return chat_parts


TOOL_SEARCH_PROXY_NAME = "codex_tool_search_proxy"
EXECUTABLE_RESPONSES_TOOLS = {"function", "custom", "tool_search"}


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def register_tool_kind(
    name: Any,
    kind: str,
    context: ResponsesRequestContext,
    *,
    param: str,
) -> str:
    if not isinstance(name, str) or not name:
        raise AdapterError("tool name must be a non-empty string", param=param)
    if name == TOOL_SEARCH_PROXY_NAME and kind != "tool_search":
        raise AdapterError("tool name conflicts with the reserved tool-search wrapper", param=param)
    previous = context.tool_kinds.get(name)
    if previous is not None and previous != kind:
        raise AdapterError("tool name is used by conflicting tool kinds", param=param)
    context.tool_kinds[name] = kind
    return name


def convert_response_tools(
    tools: Any,
    tool_choice: Any,
    context: ResponsesRequestContext,
) -> tuple[list[dict[str, Any]], Any]:
    if tools is None:
        tool_list: list[Any] = []
    elif isinstance(tools, list):
        tool_list = tools
    else:
        raise AdapterError("tools must be an array", param="tools")

    converted: list[dict[str, Any]] = []
    executable_names: set[str] = set()
    seen_names: set[str] = set()
    for index, tool in enumerate(tool_list):
        tool_param = f"tools[{index}]"
        if not isinstance(tool, dict):
            raise AdapterError("tool definition must be an object", param=tool_param)
        kind = tool.get("type")
        if kind not in EXECUTABLE_RESPONSES_TOOLS:
            context.warnings.append(f"dropped_hosted_tool:{kind or 'unknown'}")
            continue

        if kind == "tool_search":
            if tool.get("execution", "client") != "client":
                context.warnings.append("dropped_hosted_tool:tool_search")
                continue
            name = register_tool_kind(
                TOOL_SEARCH_PROXY_NAME,
                "tool_search",
                context,
                param="tools",
            )
            description = tool.get("description", "")
            parameters = tool.get("parameters", {"type": "object", "properties": {}})
        else:
            name = register_tool_kind(tool.get("name"), kind, context, param="tools")
            description = tool.get("description", "")
            parameters = tool.get("parameters", {"type": "object", "properties": {}})

        if not isinstance(description, str):
            raise AdapterError("tool description must be a string", param=f"{tool_param}.description")
        if not isinstance(parameters, dict):
            raise AdapterError("tool parameters must be an object", param=f"{tool_param}.parameters")
        if name in seen_names:
            continue
        seen_names.add(name)
        executable_names.add(name)

        if kind == "custom":
            custom_format = tool.get("format", {})
            description = (
                f"{description}\n\n" if description else ""
            ) + f"Original custom tool format: {stable_json(custom_format)}"
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            }

        function: dict[str, Any] = {
            "name": name,
            "description": description,
            "parameters": deepcopy(parameters),
        }
        if kind == "function" and "strict" in tool:
            if not isinstance(tool["strict"], bool):
                raise AdapterError("tool strict must be a boolean", param=f"{tool_param}.strict")
            function["strict"] = tool["strict"]
        converted.append({"type": "function", "function": function})

    converted_choice: Any = None
    if tool_choice is None:
        return converted, converted_choice
    if isinstance(tool_choice, str):
        if tool_choice not in {"auto", "none", "required"}:
            raise AdapterError("unsupported tool_choice", param="tool_choice")
        if tool_choice == "required" and not converted:
            raise AdapterError("tool_choice=required has no executable tools", param="tool_choice")
        if tool_choice == "auto" and not converted:
            return converted, None
        return converted, tool_choice
    if not isinstance(tool_choice, dict):
        raise AdapterError("tool_choice must be a string or object", param="tool_choice")

    choice_type = tool_choice.get("type")
    if choice_type == "tool_search":
        choice_name = TOOL_SEARCH_PROXY_NAME
    elif choice_type in {"function", "custom"}:
        choice_name = tool_choice.get("name")
    else:
        raise AdapterError("forced hosted or unknown tools cannot be executed", param="tool_choice")
    if not isinstance(choice_name, str) or choice_name not in executable_names:
        raise AdapterError("forced tool is not available to the Chat upstream", param="tool_choice")
    return converted, {"type": "function", "function": {"name": choice_name}}


def serialize_chat_tool_arguments(value: Any) -> str:
    if isinstance(value, str):
        try:
            json.loads(value)
        except (TypeError, ValueError):
            return stable_json(value)
        return value
    return stable_json(value)


def convert_call_item_to_chat(
    item: dict[str, Any],
    context: ResponsesRequestContext,
    *,
    param: str,
) -> dict[str, Any]:
    item_type = item.get("type")
    call_id = item.get("call_id") or item.get("id")
    if not isinstance(call_id, str) or not call_id:
        raise AdapterError("tool call requires call_id", param=f"{param}.call_id")

    if item_type == "function_call":
        name = register_tool_kind(item.get("name"), "function", context, param=f"{param}.name")
        arguments = serialize_chat_tool_arguments(item.get("arguments", {}))
    elif item_type == "custom_tool_call":
        name = register_tool_kind(item.get("name"), "custom", context, param=f"{param}.name")
        custom_input = item.get("input", "")
        if not isinstance(custom_input, str):
            raise AdapterError("custom tool input must be a string", param=f"{param}.input")
        arguments = stable_json({"input": custom_input})
    elif item_type == "tool_search_call":
        name = register_tool_kind(
            TOOL_SEARCH_PROXY_NAME,
            "tool_search",
            context,
            param=f"{param}.type",
        )
        arguments = serialize_chat_tool_arguments(item.get("arguments", {}))
    else:
        raise AdapterError("unsupported tool call item", param=f"{param}.type")

    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def register_tool_search_output_tools(
    item: dict[str, Any],
    context: ResponsesRequestContext,
    *,
    param: str,
) -> None:
    tools = item.get("tools")
    if not isinstance(tools, list):
        raise AdapterError("tool_search_output.tools must be an array", param=f"{param}.tools")
    for index, tool in enumerate(tools):
        tool_param = f"{param}.tools[{index}]"
        if not isinstance(tool, dict):
            raise AdapterError("loaded tool must be an object", param=tool_param)
        kind = tool.get("type")
        if kind not in {"function", "custom"}:
            context.warnings.append(f"dropped_loaded_tool:{kind or 'unknown'}")
            continue
        register_tool_kind(tool.get("name"), kind, context, param=f"{tool_param}.name")


def convert_call_output_to_chat(
    item: dict[str, Any],
    context: ResponsesRequestContext,
    *,
    param: str,
) -> dict[str, Any]:
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        raise AdapterError("tool output requires call_id", param=f"{param}.call_id")
    if item.get("type") == "tool_search_output":
        register_tool_search_output_tools(item, context, param=param)
        execution = item.get("execution", "client")
        if execution != "client":
            raise AdapterError("only client tool-search output is supported", param=f"{param}.execution")
        content = stable_json({"execution": execution, "tools": item["tools"]})
    else:
        output = item.get("output", "")
        content = output if isinstance(output, str) else stable_json(output)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def convert_response_input(
    input_value: Any,
    context: ResponsesRequestContext,
) -> list[dict[str, Any]]:
    if input_value is None:
        return []
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    if not isinstance(input_value, list):
        raise AdapterError("input must be a string or array", param="input")

    messages: list[dict[str, Any]] = []
    pending_tool_calls: list[dict[str, Any]] = []

    def flush_tool_calls() -> None:
        if pending_tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": list(pending_tool_calls),
                }
            )
            pending_tool_calls.clear()

    for index, item in enumerate(input_value):
        item_param = f"input[{index}]"
        if not isinstance(item, dict):
            raise AdapterError("input item must be an object", param=item_param)
        item_type = item.get("type")
        if item_type == "reasoning":
            continue
        if item_type in {"function_call", "custom_tool_call", "tool_search_call"}:
            pending_tool_calls.append(
                convert_call_item_to_chat(item, context, param=item_param)
            )
            continue
        flush_tool_calls()
        if item_type in {
            "function_call_output",
            "custom_tool_call_output",
            "tool_search_output",
        }:
            messages.append(convert_call_output_to_chat(item, context, param=item_param))
            continue
        if item_type != "message":
            raise AdapterError("unsupported Responses input item", param=f"{item_param}.type")
        role = item.get("role")
        if role not in {"developer", "system", "user", "assistant"}:
            raise AdapterError("unsupported message role", param=f"{item_param}.role")
        chat_role = "system" if role == "developer" else role
        messages.append(
            {
                "role": chat_role,
                "content": convert_message_content(
                    item.get("content"),
                    role=chat_role,
                    param=f"{item_param}.content",
                ),
            }
        )
    flush_tool_calls()
    return messages


def convert_text_format(value: Any) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise AdapterError("text.format must be an object", param="text.format")
    format_type = value.get("type")
    if format_type == "text":
        return None
    if format_type == "json_object":
        return {"type": "json_object"}
    if format_type != "json_schema":
        raise AdapterError("unsupported text format", param="text.format.type")

    name = value.get("name")
    schema = value.get("schema")
    if not isinstance(name, str) or not name:
        raise AdapterError("json_schema requires a name", param="text.format.name")
    if not isinstance(schema, dict):
        raise AdapterError("json_schema requires a schema object", param="text.format.schema")
    json_schema: dict[str, Any] = {"name": name, "schema": deepcopy(schema)}
    if "strict" in value:
        if not isinstance(value["strict"], bool):
            raise AdapterError("json_schema strict must be a boolean", param="text.format.strict")
        json_schema["strict"] = value["strict"]
    if "description" in value:
        if not isinstance(value["description"], str):
            raise AdapterError(
                "json_schema description must be a string",
                param="text.format.description",
            )
        json_schema["description"] = value["description"]
    return {"type": "json_schema", "json_schema": json_schema}


def map_reasoning_effort(value: Any, compat: dict[str, Any]) -> Optional[str]:
    allowed = {"none", "minimal", "low", "medium", "high", "xhigh"}
    if not isinstance(value, str) or value not in allowed:
        raise AdapterError("unsupported reasoning effort", param="reasoning.effort")
    mapped = (compat.get("reasoning_effort_map") or {}).get(value, value)
    if mapped is None:
        return None
    if not isinstance(mapped, str) or mapped not in allowed:
        raise AdapterError("unsupported mapped reasoning effort", param="reasoning.effort")
    return mapped


def responses_to_chat_request(
    body: Any,
    model_map: dict[str, str],
    compat: dict[str, Any],
) -> tuple[dict[str, Any], ResponsesRequestContext]:
    if not isinstance(body, dict):
        raise AdapterError("request body must be a JSON object")
    for stateful_field in ("previous_response_id", "conversation"):
        if stateful_field in body:
            raise AdapterError(
                f"{stateful_field} cannot be represented by a Chat Completions upstream",
                param=stateful_field,
            )
    if body.get("background") is True:
        raise AdapterError(
            "background generation cannot be represented by a Chat Completions upstream",
            param="background",
        )

    client_model = body.get("model")
    if not isinstance(client_model, str) or not client_model:
        raise AdapterError("model is required", param="model")
    upstream_model = model_map.get(client_model, client_model)
    if not isinstance(upstream_model, str) or not upstream_model:
        raise AdapterError("mapped model must be a non-empty string", param="model")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise AdapterError("stream must be a boolean", param="stream")
    context = ResponsesRequestContext(
        client_model=client_model,
        upstream_model=upstream_model,
        stream=stream,
    )

    converted_tools, converted_tool_choice = convert_response_tools(
        body.get("tools"),
        body.get("tool_choice"),
        context,
    )

    messages: list[dict[str, Any]] = []
    if "instructions" in body:
        instructions = body["instructions"]
        if not isinstance(instructions, str):
            raise AdapterError("instructions must be a string", param="instructions")
        messages.append({"role": "system", "content": instructions})
    messages.extend(convert_response_input(body.get("input"), context))

    chat_body: dict[str, Any] = {
        "model": upstream_model,
        "messages": messages,
        "stream": stream,
    }
    if converted_tools:
        chat_body["tools"] = converted_tools
    if converted_tool_choice is not None:
        chat_body["tool_choice"] = converted_tool_choice

    reasoning = body.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            raise AdapterError("reasoning must be an object", param="reasoning")
        if "effort" in reasoning:
            mapped_effort = map_reasoning_effort(reasoning["effort"], compat)
            if mapped_effort is not None:
                chat_body["reasoning_effort"] = mapped_effort

    if "max_output_tokens" in body:
        max_tokens = body["max_output_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise AdapterError(
                "max_output_tokens must be a positive integer",
                param="max_output_tokens",
            )
        chat_body["max_completion_tokens"] = max_tokens

    text_config = body.get("text")
    if text_config is not None:
        if not isinstance(text_config, dict):
            raise AdapterError("text must be an object", param="text")
        if "verbosity" in text_config:
            verbosity = text_config["verbosity"]
            if verbosity not in {"low", "medium", "high"}:
                raise AdapterError("unsupported verbosity", param="text.verbosity")
            chat_body["verbosity"] = verbosity
        if "format" in text_config:
            response_format = convert_text_format(text_config["format"])
            if response_format is not None:
                chat_body["response_format"] = response_format

    if "parallel_tool_calls" in body:
        parallel_tool_calls = body["parallel_tool_calls"]
        if not isinstance(parallel_tool_calls, bool):
            raise AdapterError(
                "parallel_tool_calls must be a boolean",
                param="parallel_tool_calls",
            )
        chat_body["parallel_tool_calls"] = parallel_tool_calls

    if compat.get("pass_store") and "store" in body:
        if not isinstance(body["store"], bool):
            raise AdapterError("store must be a boolean", param="store")
        chat_body["store"] = body["store"]
    if compat.get("pass_prompt_cache_key") and "prompt_cache_key" in body:
        if not isinstance(body["prompt_cache_key"], str):
            raise AdapterError("prompt_cache_key must be a string", param="prompt_cache_key")
        chat_body["prompt_cache_key"] = body["prompt_cache_key"]
    if stream and compat.get("send_stream_options"):
        chat_body["stream_options"] = {"include_usage": True}

    return chat_body, context


def empty_responses_usage() -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0,
    }


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def convert_chat_usage(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return empty_responses_usage()
    prompt_details = usage.get("prompt_tokens_details")
    completion_details = usage.get("completion_tokens_details")
    return {
        "input_tokens": _non_negative_int(usage.get("prompt_tokens")),
        "input_tokens_details": {
            "cached_tokens": _non_negative_int(
                prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
            )
        },
        "output_tokens": _non_negative_int(usage.get("completion_tokens")),
        "output_tokens_details": {
            "reasoning_tokens": _non_negative_int(
                completion_details.get("reasoning_tokens")
                if isinstance(completion_details, dict)
                else None
            )
        },
        "total_tokens": _non_negative_int(usage.get("total_tokens")),
    }


def new_compat_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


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
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "background": False,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": None,
        "max_output_tokens": None,
        "model": context.client_model,
        "output": output,
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": None,
        "store": False,
        "temperature": None,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "truncation": "disabled",
        "usage": usage if usage is not None else empty_responses_usage(),
        "metadata": {},
    }


def parse_untyped_arguments(arguments: str) -> Any:
    try:
        return json.loads(arguments)
    except (TypeError, ValueError):
        return arguments


def chat_tool_call_to_response_item(
    tool_call: Any,
    context: ResponsesRequestContext,
) -> dict[str, Any]:
    if not isinstance(tool_call, dict):
        raise AdapterError("Chat tool call must be an object")
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise AdapterError("Chat tool call requires a function object")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise AdapterError("Chat tool call requires a function name")
    arguments_value = function.get("arguments", "")
    arguments = arguments_value if isinstance(arguments_value, str) else stable_json(arguments_value)
    call_id = tool_call.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = new_compat_id("call")
    kind = context.tool_kinds.get(name, "function")

    if kind == "custom":
        parsed = parse_untyped_arguments(arguments)
        custom_input = (
            parsed["input"]
            if isinstance(parsed, dict) and isinstance(parsed.get("input"), str)
            else arguments
        )
        return {
            "id": new_compat_id("ctc"),
            "type": "custom_tool_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "input": custom_input,
        }
    if kind == "tool_search":
        return {
            "id": new_compat_id("tsc"),
            "type": "tool_search_call",
            "status": "completed",
            "call_id": call_id,
            "arguments": parse_untyped_arguments(arguments),
            "execution": "client",
        }
    return {
        "id": new_compat_id("fc"),
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def chat_completion_to_response(
    payload: Any,
    context: ResponsesRequestContext,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AdapterError("Chat Completions response must be a JSON object", status_code=502)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise AdapterError("Chat Completions response has no choices", status_code=502)
    if len(choices) > 1:
        context.warnings.append("multiple_choices_ignored")
    choice = next(
        (candidate for candidate in choices if isinstance(candidate, dict) and candidate.get("index") == 0),
        choices[0],
    )
    if not isinstance(choice, dict):
        raise AdapterError("Chat Completions choice must be an object", status_code=502)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise AdapterError("Chat Completions choice has no message", status_code=502)

    finish_reason = choice.get("finish_reason")
    status = "completed"
    incomplete_details: Optional[dict[str, Any]] = None
    if finish_reason == "length":
        status = "incomplete"
        incomplete_details = {"reason": "max_output_tokens"}
    elif finish_reason == "content_filter":
        status = "incomplete"
        incomplete_details = {"reason": "content_filter"}

    output: list[dict[str, Any]] = []
    content_parts: list[dict[str, Any]] = []
    content = message.get("content")
    if isinstance(content, str) and content:
        content_parts.append(
            {
                "type": "output_text",
                "text": content,
                "annotations": [],
                "logprobs": [],
            }
        )
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal:
        content_parts.append({"type": "refusal", "refusal": refusal})
    if content_parts:
        output.append(
            {
                "id": new_compat_id("msg"),
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": content_parts,
            }
        )

    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        raise AdapterError("Chat tool_calls must be an array", status_code=502)
    output.extend(chat_tool_call_to_response_item(call, context) for call in tool_calls)

    usage_value = payload.get("usage")
    if not isinstance(usage_value, dict):
        context.warnings.append("missing_usage")
    created = payload.get("created")
    created_at = created if isinstance(created, int) and not isinstance(created, bool) else int(time.time())
    return build_response_envelope(
        context,
        response_id=new_compat_id("resp"),
        created_at=created_at,
        status=status,
        output=output,
        usage=convert_chat_usage(usage_value),
        incomplete_details=incomplete_details,
    )


@dataclass(frozen=True)
class SSEEvent:
    data: str
    event: Optional[str] = None
    event_id: Optional[str] = None


class SSEDecoder:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._data_lines: list[bytes] = []
        self._event: Optional[bytes] = None
        self._event_id: Optional[bytes] = None

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        if not isinstance(chunk, bytes):
            raise TypeError("SSEDecoder.feed expects bytes")
        self._buffer.extend(chunk)
        events: list[SSEEvent] = []
        while True:
            newline = self._buffer.find(b"\n")
            if newline < 0:
                break
            line = bytes(self._buffer[:newline])
            del self._buffer[: newline + 1]
            if line.endswith(b"\r"):
                line = line[:-1]
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        return events

    def finish(self) -> list[SSEEvent]:
        events: list[SSEEvent] = []
        if self._buffer:
            line = bytes(self._buffer)
            self._buffer.clear()
            if line.endswith(b"\r"):
                line = line[:-1]
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        event = self._dispatch()
        if event is not None:
            events.append(event)
        return events

    def _process_line(self, line: bytes) -> Optional[SSEEvent]:
        if not line:
            return self._dispatch()
        if line.startswith(b":"):
            return None
        if b":" in line:
            field_name, value = line.split(b":", 1)
            if value.startswith(b" "):
                value = value[1:]
        else:
            field_name, value = line, b""
        if field_name == b"data":
            self._data_lines.append(value)
        elif field_name == b"event":
            self._event = value
        elif field_name == b"id" and b"\x00" not in value:
            self._event_id = value
        return None

    def _dispatch(self) -> Optional[SSEEvent]:
        if not self._data_lines:
            self._event = None
            self._event_id = None
            return None
        try:
            data = b"\n".join(self._data_lines).decode("utf-8")
            event = self._event.decode("utf-8") if self._event is not None else None
            event_id = self._event_id.decode("utf-8") if self._event_id is not None else None
        except UnicodeDecodeError as exc:
            raise AdapterError("upstream SSE event is not valid UTF-8", status_code=502) from exc
        finally:
            self._data_lines.clear()
            self._event = None
            self._event_id = None
        return SSEEvent(data=data, event=event or None, event_id=event_id)


@dataclass
class StreamTextState:
    choice_index: int
    output_index: int
    item_id: str
    text_parts: list[str] = field(default_factory=list)
    added: bool = False
    closed: bool = False


@dataclass
class StreamToolState:
    choice_index: int
    tool_index: int
    output_index: int
    item_id: str
    call_id: str
    name: str = ""
    kind: str = "function"
    argument_parts: list[str] = field(default_factory=list)
    emitted_argument_parts: int = 0
    added: bool = False
    closed: bool = False


class ResponsesStreamTranslator:
    def __init__(
        self,
        context: ResponsesRequestContext,
        *,
        id_factory: Callable[[str], str] = new_compat_id,
    ) -> None:
        self.context = context
        self._id_factory = id_factory
        self._response_id = id_factory("resp")
        self._created_at = 0
        self._sequence_number = 0
        self._next_output_index = 0
        self._text_states: dict[int, StreamTextState] = {}
        self._tool_states: dict[tuple[int, int], StreamToolState] = {}
        self._final_output: dict[int, dict[str, Any]] = {}
        self._usage = empty_responses_usage()
        self._started = False
        self._terminal = False
        self._status = "completed"
        self._incomplete_details: Optional[dict[str, Any]] = None

    def emit(self, event_type: str, **fields: Any) -> bytes:
        payload = {
            "type": event_type,
            "sequence_number": self._sequence_number,
            **fields,
        }
        self._sequence_number += 1
        return f"data: {stable_json(payload)}\n\n".encode("utf-8")

    def _allocate_output_index(self) -> int:
        output_index = self._next_output_index
        self._next_output_index += 1
        return output_index

    def _response_snapshot(
        self,
        status: str,
        *,
        error: Optional[dict[str, Any]] = None,
        include_usage: bool = True,
    ) -> dict[str, Any]:
        response = build_response_envelope(
            self.context,
            response_id=self._response_id,
            created_at=self._created_at,
            status=status,
            output=[self._final_output[index] for index in sorted(self._final_output)],
            usage=self._usage,
            error=error,
            incomplete_details=self._incomplete_details,
        )
        if not include_usage:
            response["usage"] = None
        return response

    def _start(self, payload: dict[str, Any]) -> list[bytes]:
        if self._started:
            return []
        created = payload.get("created")
        if isinstance(created, int) and not isinstance(created, bool):
            self._created_at = created
        else:
            self._created_at = int(time.time())
        self._started = True
        return [
            self.emit(
                "response.created",
                response=self._response_snapshot("in_progress", include_usage=False),
            )
        ]

    def translate(self, event: SSEEvent) -> list[bytes]:
        if self._terminal:
            return []
        if event.data == "[DONE]":
            try:
                output = self._finalize_all()
            except AdapterError as exc:
                return self._fail("invalid_upstream_sse", str(exc), exc)
            terminal_type = "response.incomplete" if self._status == "incomplete" else "response.completed"
            output.append(
                self.emit(
                    terminal_type,
                    response=self._response_snapshot(self._status),
                )
            )
            self._terminal = True
            return output

        try:
            payload = json.loads(event.data)
        except (TypeError, ValueError) as exc:
            return self._fail("invalid_upstream_sse", "upstream SSE data is not valid JSON", exc)
        if not isinstance(payload, dict):
            return self._fail("invalid_upstream_sse", "upstream SSE payload must be an object")
        if "error" in payload:
            upstream_error = payload.get("error")
            if isinstance(upstream_error, dict):
                return self._fail(
                    str(upstream_error.get("code") or "upstream_error"),
                    str(upstream_error.get("message") or "upstream stream failed"),
                    error_type=str(upstream_error.get("type") or "server_error"),
                    param=upstream_error.get("param"),
                )
            return self._fail("upstream_error", str(upstream_error or "upstream stream failed"))

        output = self._start(payload)
        if isinstance(payload.get("usage"), dict):
            self._usage = convert_chat_usage(payload["usage"])
        choices = payload.get("choices", [])
        if not isinstance(choices, list):
            return output + self._fail("invalid_upstream_sse", "upstream choices must be an array")
        try:
            for position, choice in enumerate(choices):
                if not isinstance(choice, dict):
                    raise AdapterError("upstream stream choice must be an object", status_code=502)
                choice_index_value = choice.get("index", position)
                if isinstance(choice_index_value, bool) or not isinstance(choice_index_value, int):
                    raise AdapterError("upstream choice index must be an integer", status_code=502)
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise AdapterError("upstream choice delta must be an object", status_code=502)
                content = delta.get("content")
                if content is not None:
                    if not isinstance(content, str):
                        raise AdapterError("upstream text delta must be a string", status_code=502)
                    if content:
                        output.extend(self._handle_text_delta(choice_index_value, content))
                tool_calls = delta.get("tool_calls") or []
                if not isinstance(tool_calls, list):
                    raise AdapterError("upstream tool_calls delta must be an array", status_code=502)
                for tool_position, tool_call in enumerate(tool_calls):
                    output.extend(
                        self._handle_tool_delta(choice_index_value, tool_position, tool_call)
                    )
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None:
                    output.extend(self._finish_choice(choice_index_value, finish_reason))
        except AdapterError as exc:
            output.extend(self._fail("invalid_upstream_sse", str(exc), exc))
        return output

    def finish(self, error: Optional[Exception] = None) -> list[bytes]:
        if self._terminal:
            return []
        if error is not None:
            return self._fail("upstream_stream_error", "upstream stream disconnected", error)
        return self._fail("upstream_stream_eof", "upstream stream ended before [DONE]")

    def _handle_text_delta(self, choice_index: int, delta: str) -> list[bytes]:
        state = self._text_states.get(choice_index)
        output: list[bytes] = []
        if state is None:
            state = StreamTextState(
                choice_index=choice_index,
                output_index=self._allocate_output_index(),
                item_id=self._id_factory("msg"),
            )
            self._text_states[choice_index] = state
        if state.closed:
            raise AdapterError("received text after choice was finalized", status_code=502)
        if not state.added:
            state.added = True
            output.append(
                self.emit(
                    "response.output_item.added",
                    output_index=state.output_index,
                    item={
                        "id": state.item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                )
            )
            output.append(
                self.emit(
                    "response.content_part.added",
                    item_id=state.item_id,
                    output_index=state.output_index,
                    content_index=0,
                    part={"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                )
            )
        state.text_parts.append(delta)
        output.append(
            self.emit(
                "response.output_text.delta",
                item_id=state.item_id,
                output_index=state.output_index,
                content_index=0,
                delta=delta,
                logprobs=[],
            )
        )
        return output

    def _handle_tool_delta(
        self,
        choice_index: int,
        fallback_tool_index: int,
        tool_call: Any,
    ) -> list[bytes]:
        if not isinstance(tool_call, dict):
            raise AdapterError("upstream tool call delta must be an object", status_code=502)
        tool_index_value = tool_call.get("index", fallback_tool_index)
        if isinstance(tool_index_value, bool) or not isinstance(tool_index_value, int):
            raise AdapterError("upstream tool index must be an integer", status_code=502)
        key = (choice_index, tool_index_value)
        state = self._tool_states.get(key)
        if state is None:
            upstream_call_id = tool_call.get("id")
            call_id = (
                upstream_call_id
                if isinstance(upstream_call_id, str) and upstream_call_id
                else self._id_factory("call")
            )
            state = StreamToolState(
                choice_index=choice_index,
                tool_index=tool_index_value,
                output_index=self._allocate_output_index(),
                item_id=self._id_factory("item"),
                call_id=call_id,
            )
            self._tool_states[key] = state
        if state.closed:
            raise AdapterError("received arguments after tool call was finalized", status_code=502)

        function = tool_call.get("function") or {}
        if not isinstance(function, dict):
            raise AdapterError("upstream tool function delta must be an object", status_code=502)
        name = function.get("name")
        if name is not None:
            if not isinstance(name, str) or not name:
                raise AdapterError("upstream tool name must be a string", status_code=502)
            if state.name and state.name != name:
                raise AdapterError("upstream changed tool name mid-stream", status_code=502)
            state.name = name
            state.kind = self.context.tool_kinds.get(name, "function")
            prefix = {"function": "fc", "custom": "ctc", "tool_search": "tsc"}.get(
                state.kind,
                "fc",
            )
            if state.item_id.startswith("item_"):
                state.item_id = self._id_factory(prefix)
        arguments = function.get("arguments")
        if arguments is not None:
            if not isinstance(arguments, str):
                raise AdapterError("upstream tool arguments delta must be a string", status_code=502)
            state.argument_parts.append(arguments)

        output: list[bytes] = []
        if state.name and not state.added:
            state.added = True
            output.append(
                self.emit(
                    "response.output_item.added",
                    output_index=state.output_index,
                    item=self._tool_item(state, status="in_progress", final=False),
                )
            )
        if state.added and state.kind == "function":
            while state.emitted_argument_parts < len(state.argument_parts):
                delta = state.argument_parts[state.emitted_argument_parts]
                state.emitted_argument_parts += 1
                if delta:
                    output.append(
                        self.emit(
                            "response.function_call_arguments.delta",
                            item_id=state.item_id,
                            output_index=state.output_index,
                            delta=delta,
                        )
                    )
        return output

    def _finish_choice(self, choice_index: int, finish_reason: Any) -> list[bytes]:
        if finish_reason == "length":
            self._status = "incomplete"
            self._incomplete_details = {"reason": "max_output_tokens"}
        elif finish_reason == "content_filter":
            self._status = "incomplete"
            self._incomplete_details = {"reason": "content_filter"}
        states: list[tuple[int, str, Any]] = []
        text_state = self._text_states.get(choice_index)
        if text_state is not None:
            states.append((text_state.output_index, "text", text_state))
        states.extend(
            (state.output_index, "tool", state)
            for (state_choice, _), state in self._tool_states.items()
            if state_choice == choice_index
        )
        output: list[bytes] = []
        for _, kind, state in sorted(states, key=lambda entry: entry[0]):
            if kind == "text":
                output.extend(self._finalize_text(state))
            else:
                output.extend(self._finalize_tool(state))
        return output

    def _finalize_all(self, *, failed: bool = False) -> list[bytes]:
        states: list[tuple[int, str, Any]] = [
            (state.output_index, "text", state) for state in self._text_states.values()
        ]
        states.extend(
            (state.output_index, "tool", state) for state in self._tool_states.values()
        )
        output: list[bytes] = []
        for _, kind, state in sorted(states, key=lambda entry: entry[0]):
            if kind == "text":
                output.extend(self._finalize_text(state, failed=failed))
            else:
                output.extend(self._finalize_tool(state, failed=failed))
        return output

    def _finalize_text(self, state: StreamTextState, *, failed: bool = False) -> list[bytes]:
        if state.closed or not state.added:
            return []
        state.closed = True
        text = "".join(state.text_parts)
        item_status = "incomplete" if failed or self._status == "incomplete" else "completed"
        part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
        item = {
            "id": state.item_id,
            "type": "message",
            "status": item_status,
            "role": "assistant",
            "content": [part],
        }
        self._final_output[state.output_index] = item
        return [
            self.emit(
                "response.output_text.done",
                item_id=state.item_id,
                output_index=state.output_index,
                content_index=0,
                text=text,
                logprobs=[],
            ),
            self.emit(
                "response.content_part.done",
                item_id=state.item_id,
                output_index=state.output_index,
                content_index=0,
                part=part,
            ),
            self.emit("response.output_item.done", output_index=state.output_index, item=item),
        ]

    def _finalize_tool(self, state: StreamToolState, *, failed: bool = False) -> list[bytes]:
        if state.closed:
            return []
        if not state.name:
            if failed:
                state.closed = True
                return []
            raise AdapterError("tool call ended without a name", status_code=502)
        state.closed = True
        output: list[bytes] = []
        if not state.added:
            state.added = True
            output.append(
                self.emit(
                    "response.output_item.added",
                    output_index=state.output_index,
                    item=self._tool_item(state, status="in_progress", final=False),
                )
            )
        full_arguments = "".join(state.argument_parts)
        if state.kind == "function":
            while state.emitted_argument_parts < len(state.argument_parts):
                delta = state.argument_parts[state.emitted_argument_parts]
                state.emitted_argument_parts += 1
                if delta:
                    output.append(
                        self.emit(
                            "response.function_call_arguments.delta",
                            item_id=state.item_id,
                            output_index=state.output_index,
                            delta=delta,
                        )
                    )
            output.append(
                self.emit(
                    "response.function_call_arguments.done",
                    item_id=state.item_id,
                    output_index=state.output_index,
                    arguments=full_arguments,
                )
            )
        elif state.kind == "custom":
            parsed = parse_untyped_arguments(full_arguments)
            custom_input = (
                parsed["input"]
                if isinstance(parsed, dict) and isinstance(parsed.get("input"), str)
                else full_arguments
            )
            output.append(
                self.emit(
                    "response.custom_tool_call_input.delta",
                    item_id=state.item_id,
                    output_index=state.output_index,
                    delta=custom_input,
                )
            )
            output.append(
                self.emit(
                    "response.custom_tool_call_input.done",
                    item_id=state.item_id,
                    output_index=state.output_index,
                    input=custom_input,
                )
            )
        final_status = "incomplete" if failed else "completed"
        item = self._tool_item(state, status=final_status, final=True)
        self._final_output[state.output_index] = item
        output.append(
            self.emit("response.output_item.done", output_index=state.output_index, item=item)
        )
        return output

    def _tool_item(
        self,
        state: StreamToolState,
        *,
        status: str,
        final: bool,
    ) -> dict[str, Any]:
        full_arguments = "".join(state.argument_parts)
        if state.kind == "custom":
            parsed = parse_untyped_arguments(full_arguments)
            custom_input = (
                parsed["input"]
                if isinstance(parsed, dict) and isinstance(parsed.get("input"), str)
                else (full_arguments if final else "")
            )
            return {
                "id": state.item_id,
                "type": "custom_tool_call",
                "status": status,
                "call_id": state.call_id,
                "name": state.name,
                "input": custom_input,
            }
        if state.kind == "tool_search":
            return {
                "id": state.item_id,
                "type": "tool_search_call",
                "status": status,
                "call_id": state.call_id,
                "arguments": parse_untyped_arguments(full_arguments) if final else {},
                "execution": "client",
            }
        return {
            "id": state.item_id,
            "type": "function_call",
            "status": status,
            "call_id": state.call_id,
            "name": state.name,
            "arguments": full_arguments if final else "",
        }

    def _fail(
        self,
        code: str,
        message: str,
        cause: Optional[Exception] = None,
        *,
        error_type: str = "server_error",
        param: Any = None,
    ) -> list[bytes]:
        if self._terminal:
            return []
        output = self._finalize_all(failed=True)
        error = {
            "code": code,
            "message": message,
            "type": error_type,
            "param": param,
        }
        output.append(
            self.emit(
                "error",
                code=code,
                message=message,
                param=param,
            )
        )
        output.append(
            self.emit(
                "response.failed",
                response=self._response_snapshot("failed", error=error),
            )
        )
        self._terminal = True
        return output


def adapter_error_response(error: AdapterError) -> JSONResponse:
    error_type = "invalid_request_error" if error.status_code < 500 else "server_error"
    return JSONResponse(
        {
            "error": {
                "message": str(error),
                "type": error_type,
                "param": error.param,
                "code": None,
            }
        },
        status_code=error.status_code,
    )


def generic_upstream_error_response(status_code: int) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": f"upstream Chat Completions returned HTTP {status_code}",
                "type": "upstream_error",
                "param": None,
                "code": None,
            }
        },
        status_code=status_code,
    )


async def read_bounded_response_body(
    response: httpx.Response,
    limit: int = MAX_UPSTREAM_ERROR_BODY_BYTES,
) -> tuple[bytes, bool]:
    collected = bytearray()
    sentinel_limit = limit + 1
    async for chunk in response.aiter_bytes():
        remaining = sentinel_limit - len(collected)
        if remaining <= 0:
            break
        collected.extend(chunk[:remaining])
        if len(collected) >= sentinel_limit:
            break
    truncated = len(collected) > limit
    return bytes(collected[:limit]), truncated


def collect_request_sensitive_values(
    cfg: ProxyConfig,
    request: Request,
    body: dict[str, Any],
    upstream_url: str,
    headers: dict[str, str],
) -> tuple[str, ...]:
    values: set[str] = set()

    def add(value: Any) -> None:
        if isinstance(value, str) and len(value) >= 4:
            values.add(value)

    def add_url(value: Any) -> None:
        if not isinstance(value, str):
            return
        parsed = urlsplit(value)
        add(parsed.username)
        add(parsed.password)
        add(parsed.fragment)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True):
            add(key)
            add(item)

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and len(value) >= 8:
            add(value)

    walk(body)
    add(request.headers.get("authorization"))
    add(request.headers.get("x-api-key"))
    for value in headers.values():
        add(value)
    add_url(upstream_url)
    for upstream in (cfg.data.get("upstreams") or {}).values():
        if isinstance(upstream, dict):
            add(upstream.get("api_key"))
            add_url(upstream.get("base_url"))
    for key in (cfg.data.get("local_auth") or {}).get("api_keys", []):
        add(key)
    outbound = cfg.data.get("outbound_proxy") or {}
    for name in ("url", "openai_url", "anthropic_url"):
        add_url(outbound.get(name))
    return tuple(sorted(values, key=len, reverse=True))


def redact_sensitive_text(text: str, sensitive_values: tuple[str, ...]) -> str:
    redacted = re.sub(r"(?i)\bbearer\s+[^\s,;]+", "Bearer [redacted]", text)
    for value in sensitive_values:
        redacted = redacted.replace(value, "[redacted]")
    return redacted


def normalize_openai_error(
    status_code: int,
    body: bytes,
    *,
    truncated: bool,
    sensitive_values: tuple[str, ...] = (),
) -> tuple[JSONResponse, Any]:
    parsed: Any = None
    if not truncated:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
    upstream_error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(upstream_error, dict):
        message = upstream_error.get("message")
        safe_message = (
            redact_sensitive_text(message, sensitive_values)
            if isinstance(message, str)
            else f"upstream returned HTTP {status_code}"
        )
        normalized_error = {
            "message": safe_message,
            "type": upstream_error.get("type") or "upstream_error",
            "code": upstream_error.get("code"),
            "param": upstream_error.get("param"),
        }
    else:
        suffix = " (truncated)" if truncated else ""
        normalized_error = {
            "message": f"upstream returned a non-JSON HTTP {status_code} error{suffix}",
            "type": "upstream_error",
            "code": None,
            "param": None,
        }
    return JSONResponse({"error": normalized_error}, status_code=status_code), parsed


def unsupported_optional_field_from_error(payload: Any) -> Optional[str]:
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    param = error.get("param")
    if param is not None:
        return param if isinstance(param, str) and param in OPTIONAL_CHAT_COMPAT_FIELDS else None
    message = error.get("message")
    if not isinstance(message, str):
        return None
    patterns = (
        r"(?:unsupported|unknown|unrecognized)\s+(?:request\s+)?(?:parameter|argument(?:\s+supplied)?)\s*(?::|\s)\s*['\"]?([a-z_][a-z0-9_]*)['\"]?\.?",
        r"(?:parameter\s+)?['\"]?([a-z_][a-z0-9_]*)['\"]?\s+is\s+not\s+supported(?:\s+by\s+this\s+model)?\.?",
    )
    for pattern in patterns:
        matched = re.fullmatch(pattern, message.strip(), flags=re.IGNORECASE)
        if matched:
            field_name = matched.group(1).lower()
            return field_name if field_name in OPTIONAL_CHAT_COMPAT_FIELDS else None
    return None


async def send_chat_request(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: dict[str, str],
    params: Any,
    body: dict[str, Any],
) -> httpx.Response:
    upstream_request = client.build_request(
        "POST",
        url,
        headers=headers,
        params=params,
        json=body,
    )
    return await client.send(upstream_request, stream=True)


async def send_chat_request_with_optional_retry(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: dict[str, str],
    params: Any,
    body: dict[str, Any],
    compat: dict[str, Any],
    sensitive_values: tuple[str, ...] = (),
) -> tuple[Optional[httpx.Response], Optional[JSONResponse]]:
    upstream_resp = await send_chat_request(
        client,
        url=url,
        headers=headers,
        params=params,
        body=body,
    )
    if 200 <= upstream_resp.status_code < 300:
        return upstream_resp, None

    status_code = upstream_resp.status_code
    try:
        error_body, truncated = await read_bounded_response_body(upstream_resp)
        normalized_error, parsed_error = normalize_openai_error(
            status_code,
            error_body,
            truncated=truncated,
            sensitive_values=sensitive_values,
        )
    finally:
        await upstream_resp.aclose()

    retry_field = None
    if (
        compat.get("retry_without_unsupported_optional_fields")
        and status_code in {400, 422}
    ):
        retry_field = unsupported_optional_field_from_error(parsed_error)
    if retry_field is None or retry_field not in body:
        return None, normalized_error

    retry_body = deepcopy(body)
    retry_body.pop(retry_field, None)
    retry_resp = await send_chat_request(
        client,
        url=url,
        headers=headers,
        params=params,
        body=retry_body,
    )
    if 200 <= retry_resp.status_code < 300:
        return retry_resp, None

    try:
        retry_error_body, retry_truncated = await read_bounded_response_body(retry_resp)
        retry_error, _ = normalize_openai_error(
            retry_resp.status_code,
            retry_error_body,
            truncated=retry_truncated,
            sensitive_values=sensitive_values,
        )
        return None, retry_error
    finally:
        await retry_resp.aclose()


async def handle_openai_responses(
    request: Request,
    cfg: ProxyConfig,
    pool: ClientPool,
) -> Response:
    require_local_auth(request, cfg)
    body_json, _ = await read_request_body(request, cfg)
    try:
        chat_body, context = responses_to_chat_request(
            body_json,
            cfg.data.get("model_map", {}).get("openai", {}) or {},
            cfg.responses_to_chat,
        )
    except AdapterError as exc:
        return adapter_error_response(exc)

    upstream = cfg.data["upstreams"]["openai"]
    auth_header, x_api_key = pick_upstream_key(
        request,
        upstream.get("api_key", ""),
    )
    headers = filter_headers_for_upstream(request, auth_header, x_api_key)
    upstream_url = build_upstream_url(
        upstream["base_url"],
        cfg.responses_to_chat["chat_completions_path"],
    )
    sensitive_values = collect_request_sensitive_values(
        cfg,
        request,
        chat_body,
        upstream_url,
        headers,
    )
    client = pool.get("openai")
    try:
        upstream_resp, upstream_error = await send_chat_request_with_optional_retry(
            client,
            url=upstream_url,
            headers=headers,
            params=request.query_params,
            body=chat_body,
            compat=cfg.responses_to_chat,
            sensitive_values=sensitive_values,
        )
    except httpx.HTTPError as exc:
        request.state.proxy_exception_category = type(exc).__name__
        return adapter_error_response(
            AdapterError(
                f"OpenAI-compatible upstream request failed ({type(exc).__name__})",
                status_code=502,
            )
        )
    if upstream_error is not None:
        return upstream_error
    if upstream_resp is None:
        return adapter_error_response(
            AdapterError("upstream request did not return a response", status_code=502)
        )

    if context.stream:
        close_lock = asyncio.Lock()
        closed = False

        async def close_once() -> None:
            nonlocal closed
            async with close_lock:
                if closed:
                    return
                closed = True
                await upstream_resp.aclose()

        async def translated_body():
            decoder = SSEDecoder()
            translator = ResponsesStreamTranslator(context)
            try:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        for event in decoder.feed(chunk):
                            for translated in translator.translate(event):
                                yield translated
                    for event in decoder.finish():
                        for translated in translator.translate(event):
                            yield translated
                    for translated in translator.finish():
                        yield translated
                except Exception as exc:
                    request.state.proxy_stream_exception = type(exc).__name__
                    for translated in translator.finish(exc):
                        yield translated
            finally:
                await close_once()

        return StreamingResponse(
            translated_body(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers=extract_response_headers(upstream_resp.headers),
            background=BackgroundTask(close_once),
        )

    try:
        await upstream_resp.aread()
        try:
            payload = upstream_resp.json()
        except (TypeError, ValueError) as exc:
            raise AdapterError(
                "Chat Completions upstream returned invalid JSON",
                status_code=502,
            ) from exc
        converted = chat_completion_to_response(payload, context)
        return JSONResponse(
            converted,
            status_code=upstream_resp.status_code,
            headers=extract_response_headers(upstream_resp.headers),
        )
    except AdapterError as exc:
        return adapter_error_response(exc)
    finally:
        await upstream_resp.aclose()


def unsupported_responses_operation(status_code: int, message: str) -> JSONResponse:
    response = JSONResponse(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            }
        },
        status_code=status_code,
    )
    if status_code == 405:
        response.headers["allow"] = "POST"
    return response


async def dispatch_openai_path(
    path: str,
    request: Request,
    cfg: ProxyConfig,
    pool: ClientPool,
) -> Response:
    canonical_path = canonical_api_path(path)
    if canonical_path == "responses":
        if request.method != "POST":
            return unsupported_responses_operation(
                405,
                "the Responses endpoint only supports POST",
            )
        if cfg.responses_to_chat["enabled"]:
            return await handle_openai_responses(request, cfg, pool)
        return await proxy_request("openai", canonical_path, request, cfg, pool)
    if canonical_path.startswith("responses/"):
        return unsupported_responses_operation(
            501,
            "stateful Responses sub-operations are not supported by this proxy",
        )
    return await proxy_request("openai", path, request, cfg, pool)


def should_stream_passthrough(protocol: str, method: str, path: str, body_json: Any) -> bool:
    """判断响应是否需要走流式透传，避免大 body 全量进内存。

    触发条件：
    - 客户端显式 stream=true
    - Anthropic Batches 结果下载（NDJSON，可能很大）
    - Anthropic Files 内容下载（最大 500MB）
    """
    if isinstance(body_json, dict) and body_json.get("stream"):
        return True
    if protocol != "anthropic" or method.upper() != "GET":
        return False
    p = canonical_api_path(path).rstrip("/")
    if p.startswith("messages/batches/") and p.endswith("/results"):
        return True
    if p.startswith("files/") and p.endswith("/content"):
        return True
    return False


async def proxy_request(protocol: str, path: str, request: Request, cfg: ProxyConfig, pool: ClientPool) -> Response:
    require_local_auth(request, cfg)
    upstream = cfg.data["upstreams"][protocol]
    canonical_path = canonical_api_path(path)
    body_json, body_raw = await read_request_body(request, cfg)

    if isinstance(body_json, dict):
        model_map = cfg.data.get("model_map", {}).get(protocol, {}) or {}
        if model_map:
            body_json = apply_model_map(body_json, model_map)

    if protocol == "anthropic" and canonical_path.rstrip("/") == "messages/count_tokens":
        return await handle_anthropic_count_tokens(path, request, cfg, pool, upstream, body_json, body_raw)

    auth_header, x_api_key = pick_upstream_key(request, upstream.get("api_key", ""))
    headers = filter_headers_for_upstream(request, auth_header, x_api_key)
    upstream_url = build_upstream_url(upstream["base_url"], path)
    is_stream = should_stream_passthrough(protocol, request.method, path, body_json)

    request_kwargs: dict[str, Any] = {
        "method": request.method,
        "url": upstream_url,
        "headers": headers,
        "params": request.query_params,
    }
    if body_json is not None:
        request_kwargs["json"] = body_json
    elif body_raw is not None:
        request_kwargs["content"] = body_raw

    client = pool.get(protocol)
    try:
        if is_stream:
            upstream_resp = await client.send(client.build_request(**request_kwargs), stream=True)
            # 上游错误时不能直接回流（body 还没读），先读完再用统一错误构造
            if upstream_resp.status_code >= 400:
                try:
                    await upstream_resp.aread()
                finally:
                    await upstream_resp.aclose()
                return build_upstream_error(upstream_resp)

            close_lock = asyncio.Lock()
            closed = False

            async def close_once() -> None:
                nonlocal closed
                async with close_lock:
                    if closed:
                        return
                    closed = True
                    await upstream_resp.aclose()

            async def event_stream():
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        yield chunk
                finally:
                    await close_once()

            return StreamingResponse(
                event_stream(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/octet-stream"),
                headers=extract_response_headers(upstream_resp.headers),
                background=BackgroundTask(close_once),
            )

        upstream_resp = await client.request(**request_kwargs)
        payload = try_json(upstream_resp)
        if payload is not None:
            if protocol == "openai":
                payload = ensure_openai_response_shape(
                    payload,
                    streamed=False,
                    model_fallback=(body_json or {}).get("model"),
                    compat=cfg.data["compat"]["openai"],
                )
                if canonical_path.rstrip("/") == "models" and is_codex_request(request):
                    payload = normalize_codex_models_response(payload)
            elif protocol == "anthropic" and canonical_path.rstrip("/") == "messages":
                payload = ensure_anthropic_message_shape(
                    payload,
                    model_fallback=(body_json or {}).get("model"),
                    compat=cfg.data["compat"]["anthropic"],
                )
            return JSONResponse(payload, status_code=upstream_resp.status_code, headers=extract_response_headers(upstream_resp.headers))
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
            headers=extract_response_headers(upstream_resp.headers),
        )
    except httpx.HTTPStatusError as exc:
        return build_upstream_error(exc.response)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"{protocol} upstream request failed ({type(exc).__name__})",
        ) from exc


async def handle_anthropic_count_tokens(
    path: str,
    request: Request,
    cfg: ProxyConfig,
    pool: ClientPool,
    upstream: dict[str, Any],
    body_json: Any,
    body_raw: bytes | None,
) -> Response:
    auth_header, x_api_key = pick_upstream_key(request, upstream.get("api_key", ""))
    headers = filter_headers_for_upstream(request, auth_header, x_api_key)
    upstream_url = build_upstream_url(upstream["base_url"], path)
    request_kwargs: dict[str, Any] = {
        "method": request.method,
        "url": upstream_url,
        "headers": headers,
        "params": request.query_params,
    }
    if body_json is not None:
        request_kwargs["json"] = body_json
    elif body_raw is not None:
        request_kwargs["content"] = body_raw

    client = pool.get("anthropic")
    fallback_enabled = cfg.data.get("compat", {}).get("anthropic", {}).get(
        "count_tokens_fallback",
        True,
    )
    try:
        upstream_resp = await client.request(**request_kwargs)
        if upstream_resp.status_code < 400:
            payload = try_json(upstream_resp)
            if isinstance(payload, dict):
                payload.setdefault("input_tokens", payload.get("input_tokens", 0))
                return JSONResponse(payload, status_code=upstream_resp.status_code, headers=extract_response_headers(upstream_resp.headers))
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type"),
                headers=extract_response_headers(upstream_resp.headers),
            )
        if fallback_enabled and upstream_resp.status_code in {404, 405, 501}:
            return JSONResponse({"input_tokens": estimate_anthropic_tokens(body_json or {})}, status_code=200)
        return build_upstream_error(upstream_resp)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        if fallback_enabled:
            return JSONResponse({"input_tokens": estimate_anthropic_tokens(body_json or {})}, status_code=200)
        raise HTTPException(
            status_code=502,
            detail=f"anthropic count_tokens upstream failed ({type(exc).__name__})",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"anthropic count_tokens upstream failed ({type(exc).__name__})",
        ) from exc


def build_app(cfg: ProxyConfig, pool: Optional[ClientPool] = None) -> FastAPI:
    pool = pool or ClientPool(cfg)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            if not cfg.verify_tls:
                LOGGER.warning("event=tls_verification_disabled")
            yield
        finally:
            await pool.aclose()

    app = FastAPI(title="Claude/OpenAI local proxy", version="1.2.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        client_cfg = cfg.data["http_client"]
        return {
            "ok": True,
            "adapter_enabled": bool(cfg.responses_to_chat["enabled"]),
            "verify_upstream_tls": cfg.verify_tls,
            "outbound_proxy": {
                "enabled": bool((cfg.data.get("outbound_proxy") or {}).get("enabled", False)),
                "openai_enabled": bool(cfg.outbound_proxy_for("openai")),
                "anthropic_enabled": bool(cfg.outbound_proxy_for("anthropic")),
                "trust_env": cfg.trust_env,
            },
            "limits": {
                "max_request_body_bytes": cfg.max_request_body_bytes,
                "connect_timeout_seconds": client_cfg["connect_timeout_seconds"],
                "read_timeout_seconds": cfg.httpx_timeout.read,
                "write_timeout_seconds": client_cfg["write_timeout_seconds"],
                "pool_timeout_seconds": client_cfg["pool_timeout_seconds"],
                "max_connections": client_cfg["max_connections"],
                "max_keepalive_connections": client_cfg["max_keepalive_connections"],
                "keepalive_expiry_seconds": client_cfg["keepalive_expiry_seconds"],
            },
        }

    @app.api_route("/openai/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def openai_proxy(path: str, request: Request):
        return await observe_proxy_request(
            request,
            "openai",
            lambda: dispatch_openai_path(path, request, cfg, pool),
        )

    @app.api_route("/anthropic/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def anthropic_proxy(path: str, request: Request):
        return await observe_proxy_request(
            request,
            "anthropic",
            lambda: proxy_request("anthropic", path, request, cfg, pool),
        )

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def root_proxy(path: str, request: Request):
        canonical_path = canonical_api_path(path)
        if canonical_path == "responses" or canonical_path.startswith("responses/"):
            return await observe_proxy_request(
                request,
                "openai",
                lambda: dispatch_openai_path(path, request, cfg, pool),
            )
        if canonical_path == "chat/completions":
            return await observe_proxy_request(
                request,
                "openai",
                lambda: dispatch_openai_path(path, request, cfg, pool),
            )
        if canonical_path == "models" and is_codex_request(request):
            return await observe_proxy_request(
                request,
                "openai",
                lambda: dispatch_openai_path(path, request, cfg, pool),
            )
        if path.startswith("v1/"):
            return await observe_proxy_request(
                request,
                "anthropic",
                lambda: proxy_request("anthropic", path, request, cfg, pool),
            )

        async def unknown_path() -> Response:
            raise HTTPException(status_code=404, detail="unknown path")

        return await observe_proxy_request(request, "local", unknown_path)

    return app


def main() -> None:
    config_path = os.environ.get("PROXY_CONFIG", str(Path(__file__).with_name("config.yaml")))
    cfg = ProxyConfig.load(config_path)
    app = build_app(cfg)
    uvicorn.run(app, host=cfg.listen_host, port=cfg.listen_port)


if __name__ == "__main__":
    main()
