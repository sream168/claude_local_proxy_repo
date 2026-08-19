from __future__ import annotations

import unittest
from copy import deepcopy
from typing import Any, Callable

import httpx
from fastapi import HTTPException
from starlette.requests import Request

from proxy import (
    DEFAULT_CONFIG,
    ClientPool,
    ProxyConfig,
    apply_model_map,
    build_app,
    deep_merge,
    extract_response_headers,
    filter_headers_for_upstream,
    read_request_body,
    require_local_auth,
)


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


def asgi_request(
    *,
    method: str = "POST",
    headers: list[tuple[bytes, bytes]] | None = None,
    body_frames: list[bytes] | None = None,
) -> tuple[Request, list[int]]:
    frames = list(body_frames or [b""])
    receive_calls = [0]

    async def receive() -> dict[str, Any]:
        index = receive_calls[0]
        receive_calls[0] += 1
        if index >= len(frames):
            return {"type": "http.disconnect"}
        return {
            "type": "http.request",
            "body": frames[index],
            "more_body": index < len(frames) - 1,
        }

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": "/test",
        "raw_path": b"/test",
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("proxy.test", 80),
    }
    return Request(scope, receive), receive_calls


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


class ConfigTests(unittest.TestCase):
    def test_default_openai_model_mappings_are_identity_mappings(self) -> None:
        self.assertEqual(DEFAULT_CONFIG["model_map"]["openai"]["gpt-5.5"], "gpt-5.5")
        self.assertEqual(DEFAULT_CONFIG["model_map"]["openai"]["gpt-5.4"], "gpt-5.4")

    def test_responses_adapter_defaults_match_the_approved_contract(self) -> None:
        self.assertEqual(
            DEFAULT_CONFIG["compat"]["openai"]["responses_to_chat"],
            {
                "enabled": True,
                "chat_completions_path": "chat/completions",
                "reasoning_effort_map": {"xhigh": "xhigh", "high": "high"},
                "retry_without_unsupported_optional_fields": True,
                "send_stream_options": False,
                "pass_store": False,
                "pass_prompt_cache_key": False,
            },
        )
        self.assertEqual(DEFAULT_CONFIG["max_request_body_bytes"], 32 * 1024 * 1024)
        self.assertEqual(
            DEFAULT_CONFIG["http_client"],
            {
                "connect_timeout_seconds": 10,
                "read_timeout_seconds": None,
                "write_timeout_seconds": 60,
                "pool_timeout_seconds": 10,
                "max_connections": 100,
                "max_keepalive_connections": 20,
                "keepalive_expiry_seconds": 30,
            },
        )

    def test_read_timeout_falls_back_to_legacy_timeout(self) -> None:
        cfg = test_config(timeout_seconds=321, http_client={"read_timeout_seconds": None})
        self.assertEqual(cfg.httpx_timeout.read, 321)

    def test_explicit_split_timeouts_and_limits_are_exposed(self) -> None:
        cfg = test_config(
            http_client={
                "connect_timeout_seconds": 2,
                "read_timeout_seconds": 3,
                "write_timeout_seconds": 4,
                "pool_timeout_seconds": 5,
                "max_connections": 40,
                "max_keepalive_connections": 10,
                "keepalive_expiry_seconds": 15,
            }
        )
        self.assertEqual(
            (cfg.httpx_timeout.connect, cfg.httpx_timeout.read, cfg.httpx_timeout.write, cfg.httpx_timeout.pool),
            (2, 3, 4, 5),
        )
        self.assertEqual(cfg.httpx_limits.max_connections, 40)
        self.assertEqual(cfg.httpx_limits.max_keepalive_connections, 10)
        self.assertEqual(cfg.httpx_limits.keepalive_expiry, 15)

    def test_invalid_upstream_url_is_rejected(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"upstreams": {"openai": {"base_url": "file:///tmp/api"}}},
        )
        with self.assertRaisesRegex(ValueError, "upstreams.openai.base_url"):
            ProxyConfig(data=data)

    def test_non_positive_request_limit_is_rejected(self) -> None:
        data = deep_merge(deepcopy(DEFAULT_CONFIG), {"max_request_body_bytes": 0})
        with self.assertRaisesRegex(ValueError, "max_request_body_bytes"):
            ProxyConfig(data=data)

    def test_invalid_effort_map_is_rejected(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"compat": {"openai": {"responses_to_chat": {"reasoning_effort_map": {"xhigh": "turbo"}}}}},
        )
        with self.assertRaisesRegex(ValueError, "reasoning_effort_map"):
            ProxyConfig(data=data)

    def test_absolute_chat_completions_path_is_rejected(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"compat": {"openai": {"responses_to_chat": {"chat_completions_path": "https://bad.test/v1"}}}},
        )
        with self.assertRaisesRegex(ValueError, "chat_completions_path"):
            ProxyConfig(data=data)

    def test_parent_traversal_chat_completions_path_is_rejected(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"compat": {"openai": {"responses_to_chat": {"chat_completions_path": "../chat/completions"}}}},
        )
        with self.assertRaisesRegex(ValueError, "chat_completions_path"):
            ProxyConfig(data=data)

    def test_non_positive_pool_limit_is_rejected(self) -> None:
        data = deep_merge(deepcopy(DEFAULT_CONFIG), {"http_client": {"max_connections": 0}})
        with self.assertRaisesRegex(ValueError, "max_connections"):
            ProxyConfig(data=data)

    def test_keepalive_pool_cannot_exceed_total_pool(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"http_client": {"max_connections": 2, "max_keepalive_connections": 3}},
        )
        with self.assertRaisesRegex(ValueError, "max_keepalive_connections"):
            ProxyConfig(data=data)

    def test_invalid_model_map_type_is_rejected(self) -> None:
        data = deep_merge(deepcopy(DEFAULT_CONFIG), {"model_map": {"openai": ["not-a-map"]}})
        with self.assertRaisesRegex(ValueError, "model_map.openai"):
            ProxyConfig(data=data)

    def test_enabled_local_auth_requires_at_least_one_key(self) -> None:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {"local_auth": {"enabled": True, "api_keys": []}},
        )
        with self.assertRaisesRegex(ValueError, "local_auth.api_keys"):
            ProxyConfig(data=data)


class SecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_declared_body_over_limit_is_rejected_before_reading(self) -> None:
        request, receive_calls = asgi_request(
            headers=[(b"content-length", b"6"), (b"content-type", b"application/json")],
            body_frames=[b"123456"],
        )
        with self.assertRaises(HTTPException) as caught:
            await read_request_body(request, test_config(max_request_body_bytes=5))
        self.assertEqual(caught.exception.status_code, 413)
        self.assertEqual(receive_calls[0], 0)

    async def test_chunked_body_stops_after_crossing_limit(self) -> None:
        request, receive_calls = asgi_request(
            headers=[(b"content-type", b"application/json")],
            body_frames=[b"123", b"456", b"unread"],
        )
        with self.assertRaises(HTTPException) as caught:
            await read_request_body(request, test_config(max_request_body_bytes=5))
        self.assertEqual(caught.exception.status_code, 413)
        self.assertEqual(receive_calls[0], 2)

    async def test_invalid_content_lengths_are_rejected(self) -> None:
        cases = [
            [(b"content-length", b"-1")],
            [(b"content-length", b"1.5")],
            [(b"content-length", b"abc")],
            [(b"content-length", b"1"), (b"content-length", b"1")],
            [(b"content-length", b"1"), (b"content-length", b"2")],
        ]
        for headers in cases:
            with self.subTest(headers=headers):
                request, receive_calls = asgi_request(headers=headers, body_frames=[b"x"])
                with self.assertRaises(HTTPException) as caught:
                    await read_request_body(request, test_config(max_request_body_bytes=5))
                self.assertEqual(caught.exception.status_code, 400)
                self.assertEqual(receive_calls[0], 0)

    async def test_local_auth_accepts_configured_key_and_rejects_wrong_key(self) -> None:
        cfg = ProxyConfig(
            data=deep_merge(
                deepcopy(DEFAULT_CONFIG),
                {"local_auth": {"enabled": True, "api_keys": ["expected-key"]}},
            )
        )
        accepted, _ = asgi_request(headers=[(b"authorization", b"Bearer expected-key")])
        require_local_auth(accepted, cfg)

        rejected, _ = asgi_request(headers=[(b"x-api-key", b"wrong-key")])
        with self.assertRaises(HTTPException) as caught:
            require_local_auth(rejected, cfg)
        self.assertEqual(caught.exception.status_code, 401)

    async def test_request_headers_remove_fixed_and_connection_named_fields(self) -> None:
        blocked = {
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "proxy-connection",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
            "host",
            "content-length",
            "accept-encoding",
            "foo",
        }
        raw_headers = [(name.encode(), b"secret") for name in sorted(blocked - {"connection"})]
        raw_headers.extend(
            [
                (b"connection", b"keep-alive, Foo"),
                (b"x-request-id", b"safe-id"),
                (b"authorization", b"Bearer incoming"),
                (b"x-api-key", b"incoming-key"),
            ]
        )
        request, _ = asgi_request(headers=raw_headers)
        filtered = filter_headers_for_upstream(request, "Bearer upstream", "upstream-key")
        names = {name.lower() for name in filtered}

        self.assertTrue(blocked.isdisjoint(names))
        self.assertEqual(filtered["Authorization"], "Bearer upstream")
        self.assertEqual(filtered["X-Api-Key"], "upstream-key")
        self.assertEqual(filtered["x-request-id"], "safe-id")

    async def test_response_headers_remove_fixed_and_connection_named_fields(self) -> None:
        headers = httpx.Headers(
            [
                ("connection", "keep-alive, Foo"),
                ("keep-alive", "timeout=5"),
                ("proxy-connection", "close"),
                ("foo", "secret"),
                ("transfer-encoding", "chunked"),
                ("content-length", "3"),
                ("x-upstream-request-id", "visible"),
            ]
        )
        filtered = extract_response_headers(headers)
        self.assertEqual(filtered, {"x-upstream-request-id": "visible"})


class ClientPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_clients_are_reused_by_transport_key_and_closed(self) -> None:
        created: list[tuple[dict[str, Any], httpx.AsyncClient]] = []

        def factory(**kwargs: Any) -> httpx.AsyncClient:
            client = httpx.AsyncClient(
                timeout=kwargs["timeout"],
                limits=kwargs["limits"],
                transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
            )
            created.append((kwargs, client))
            return client

        cfg = test_config(
            outbound_proxy={
                "enabled": True,
                "url": "",
                "openai_url": "http://openai-proxy.test:8080",
                "anthropic_url": "http://anthropic-proxy.test:8080",
                "trust_env": False,
            }
        )
        pool = ClientPool(cfg, client_factory=factory)

        openai_first = pool.get("openai")
        openai_second = pool.get("openai")
        anthropic = pool.get("anthropic")

        self.assertIs(openai_first, openai_second)
        self.assertIsNot(openai_first, anthropic)
        self.assertEqual(len(created), 2)
        timeout = created[0][0]["timeout"]
        limits = created[0][0]["limits"]
        self.assertEqual(
            (timeout.connect, timeout.read, timeout.write, timeout.pool),
            (10, 600, 60, 10),
        )
        self.assertEqual(limits.max_connections, 100)
        self.assertEqual(limits.max_keepalive_connections, 20)
        self.assertEqual(limits.keepalive_expiry, 30)
        await pool.aclose()
        self.assertTrue(all(client.is_closed for _, client in created))
