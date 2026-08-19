from __future__ import annotations

import json
import os
import secrets
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

DEFAULT_CONFIG: dict[str, Any] = {
    "listen_host": "127.0.0.1",
    "listen_port": 4000,
    "timeout_seconds": 600,
    "allow_insecure_upstream_tls": True,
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
        "openai": {},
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

    valid_keys = {str(x).strip() for x in (local_auth.get("api_keys", []) or []) if str(x).strip()}
    if not valid_keys:
        raise HTTPException(status_code=500, detail="local_auth.enabled=true but no local_auth.api_keys configured")

    auth_header = request.headers.get("authorization", "")
    x_api_key = request.headers.get("x-api-key", "")

    presented: Optional[str] = None
    if local_auth.get("accept_bearer", True) and auth_header.lower().startswith("bearer "):
        presented = auth_header[7:].strip()
    if not presented and local_auth.get("accept_x_api_key", True) and x_api_key:
        presented = x_api_key.strip()

    if not presented or presented not in valid_keys:
        raise HTTPException(status_code=401, detail="invalid local proxy api key")


def filter_headers_for_upstream(request: Request, auth_header: Optional[str], x_api_key: Optional[str]) -> dict[str, str]:
    passthrough: dict[str, str] = {}
    blocked = {
        "host",
        "content-length",
        "connection",
        "accept-encoding",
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


def ensure_openai_response_shape(payload: Any, *, streamed: bool, model_fallback: Optional[str] = None) -> Any:
    if not isinstance(payload, dict):
        return payload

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
        payload.setdefault("system_fingerprint", "")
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


def ensure_anthropic_message_shape(payload: Any, *, model_fallback: Optional[str] = None) -> Any:
    if not isinstance(payload, dict):
        return payload

    compat = DEFAULT_CONFIG["compat"]["anthropic"]
    payload.setdefault("id", f"msg_proxy_{secrets.token_hex(8)}")
    payload.setdefault("type", compat["default_message_type"])
    payload.setdefault("role", compat["default_role"])
    payload.setdefault("model", model_fallback)
    payload["content"] = normalize_anthropic_content(payload.get("content"))
    payload.setdefault("stop_reason", compat["default_stop_reason"])
    payload.setdefault("stop_sequence", None)
    payload.setdefault("usage", {"input_tokens": 0, "output_tokens": 0})
    return payload


def estimate_anthropic_tokens(body: dict[str, Any]) -> int:
    text = json.dumps(body or {}, ensure_ascii=False)
    return max(1, len(text) // 4)


def extract_response_headers(headers: httpx.Headers) -> dict[str, str]:
    allowed: dict[str, str] = {}
    for key, value in headers.items():
        lk = key.lower()
        if lk in {"content-length", "transfer-encoding", "connection", "content-encoding"}:
            continue
        if lk == "set-cookie":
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


async def read_request_body(request: Request) -> tuple[Any, bytes | None]:
    if request.method not in {"POST", "PUT", "PATCH"}:
        return None, None

    raw = await request.body()
    if not raw:
        return None, None

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type or "text/json" in content_type:
        try:
            return json.loads(raw.decode("utf-8")), raw
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid json body: {exc}") from exc
    return None, raw


def build_upstream_url(base_url: str, path: str) -> str:
    return urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))


class ClientPool:
    """按 (verify_tls, proxy_url, trust_env) 维度复用 httpx.AsyncClient。

    避免每次请求都握手建连；同时为不同协议允许走不同出站代理。
    """

    def __init__(self, cfg: ProxyConfig) -> None:
        self._cfg = cfg
        self._clients: dict[tuple[bool, Optional[str], bool], httpx.AsyncClient] = {}

    def get(self, protocol: str) -> httpx.AsyncClient:
        proxy_url = self._cfg.outbound_proxy_for(protocol)
        key = (self._cfg.verify_tls, proxy_url, self._cfg.trust_env)
        client = self._clients.get(key)
        if client is None or client.is_closed:
            kwargs: dict[str, Any] = {
                "timeout": self._cfg.timeout_seconds,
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
            client = httpx.AsyncClient(**kwargs)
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
    p = path.rstrip("/")
    if p.startswith("v1/messages/batches/") and p.endswith("/results"):
        return True
    if p.startswith("v1/files/") and p.endswith("/content"):
        return True
    return False


async def proxy_request(protocol: str, path: str, request: Request, cfg: ProxyConfig, pool: ClientPool) -> Response:
    require_local_auth(request, cfg)
    upstream = cfg.data["upstreams"][protocol]
    body_json, body_raw = await read_request_body(request)

    if isinstance(body_json, dict):
        model_map = cfg.data.get("model_map", {}).get(protocol, {}) or {}
        if model_map:
            body_json = apply_model_map(body_json, model_map)

    if protocol == "anthropic" and path.rstrip("/") == "v1/messages/count_tokens":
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

            async def event_stream():
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk

            return StreamingResponse(
                event_stream(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/octet-stream"),
                headers=extract_response_headers(upstream_resp.headers),
                background=BackgroundTask(upstream_resp.aclose),
            )

        upstream_resp = await client.request(**request_kwargs)
        payload = try_json(upstream_resp)
        if payload is not None:
            if protocol == "openai":
                payload = ensure_openai_response_shape(payload, streamed=False, model_fallback=(body_json or {}).get("model"))
            elif protocol == "anthropic" and path.rstrip("/") == "v1/messages":
                payload = ensure_anthropic_message_shape(payload, model_fallback=(body_json or {}).get("model"))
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
        raise HTTPException(status_code=502, detail=f"{protocol} upstream request failed: {exc}") from exc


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
        if cfg.data.get("compat", {}).get("anthropic", {}).get("count_tokens_fallback", True):
            return JSONResponse({"input_tokens": estimate_anthropic_tokens(body_json or {})}, status_code=200)
        return build_upstream_error(upstream_resp)
    except httpx.HTTPError as exc:
        if cfg.data.get("compat", {}).get("anthropic", {}).get("count_tokens_fallback", True):
            return JSONResponse({"input_tokens": estimate_anthropic_tokens(body_json or {})}, status_code=200)
        raise HTTPException(status_code=502, detail=f"anthropic count_tokens upstream failed: {exc}") from exc


def build_app(cfg: ProxyConfig, pool: Optional[ClientPool] = None) -> FastAPI:
    pool = pool or ClientPool(cfg)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await pool.aclose()

    app = FastAPI(title="Claude/OpenAI local proxy", version="1.2.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "listen": f"{cfg.listen_host}:{cfg.listen_port}",
            "openai_base": cfg.data["upstreams"]["openai"]["base_url"],
            "anthropic_base": cfg.data["upstreams"]["anthropic"]["base_url"],
            "verify_upstream_tls": cfg.verify_tls,
            "outbound_proxy": {
                "enabled": bool((cfg.data.get("outbound_proxy") or {}).get("enabled", False)),
                "openai": cfg.outbound_proxy_for("openai"),
                "anthropic": cfg.outbound_proxy_for("anthropic"),
                "trust_env": cfg.trust_env,
            },
        }

    @app.api_route("/openai/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def openai_proxy(path: str, request: Request):
        return await proxy_request("openai", path, request, cfg, pool)

    @app.api_route("/anthropic/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def anthropic_proxy(path: str, request: Request):
        return await proxy_request("anthropic", path, request, cfg, pool)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def root_proxy(path: str, request: Request):
        if path.startswith("v1/"):
            return await proxy_request("anthropic", path, request, cfg, pool)
        raise HTTPException(status_code=404, detail="unknown path")

    return app


def main() -> None:
    config_path = os.environ.get("PROXY_CONFIG", str(Path(__file__).with_name("config.yaml")))
    cfg = ProxyConfig.load(config_path)
    app = build_app(cfg)
    uvicorn.run(app, host=cfg.listen_host, port=cfg.listen_port)


if __name__ == "__main__":
    main()
