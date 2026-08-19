from __future__ import annotations

import asyncio
import json
import unittest
from contextlib import suppress
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import httpx
import yaml
from fastapi import HTTPException
from starlette.requests import Request

from proxy import (
    AdapterError,
    DEFAULT_CONFIG,
    ClientPool,
    ProxyConfig,
    ResponsesRequestContext,
    ResponsesStreamTranslator,
    SSEDecoder,
    SSEEvent,
    apply_model_map,
    build_app,
    chat_completion_to_response,
    deep_merge,
    extract_response_headers,
    filter_headers_for_upstream,
    read_request_body,
    require_local_auth,
    responses_to_chat_request,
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


class GatedAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, gate_after_first: bool = False) -> None:
        self.chunks = chunks
        self.gate_after_first = gate_after_first
        self.gate = asyncio.Event()
        self.blocked = asyncio.Event()
        self.iteration_started = False
        self.closed_before_iteration = False
        self.close_calls = 0
        self.yield_count = 0

    async def __aiter__(self):
        self.iteration_started = True
        for index, chunk in enumerate(self.chunks):
            if index == 1 and self.gate_after_first:
                self.blocked.set()
                await self.gate.wait()
            self.yield_count += 1
            yield chunk

    async def aclose(self) -> None:
        self.close_calls += 1
        if not self.iteration_started:
            self.closed_before_iteration = True


class DirectASGIExchange:
    def __init__(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        method: str = "POST",
    ) -> None:
        raw_body = (
            json.dumps(body, separators=(",", ":")).encode()
            if body is not None
            else b""
        )
        headers = [(b"host", b"proxy.test")]
        if body is not None:
            headers.extend(
                [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(raw_body)).encode()),
                ]
            )
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("proxy.test", 80),
        }
        self.raw_body = raw_body
        self.messages: list[dict[str, Any]] = []
        self.first_body = asyncio.Event()
        self._request_sent = False
        self._disconnect_wait = asyncio.Event()

    async def receive(self) -> dict[str, Any]:
        if not self._request_sent:
            self._request_sent = True
            return {
                "type": "http.request",
                "body": self.raw_body,
                "more_body": False,
            }
        await self._disconnect_wait.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            self.first_body.set()

    @property
    def status_code(self) -> int:
        start = next(message for message in self.messages if message["type"] == "http.response.start")
        return start["status"]

    @property
    def response_headers(self) -> dict[bytes, bytes]:
        start = next(message for message in self.messages if message["type"] == "http.response.start")
        return dict(start["headers"])

    @property
    def response_body(self) -> bytes:
        return b"".join(
            message.get("body", b"")
            for message in self.messages
            if message["type"] == "http.response.body"
        )


def test_config(**overrides: Any) -> ProxyConfig:
    data = deep_merge(deepcopy(DEFAULT_CONFIG), overrides)
    data["local_auth"]["enabled"] = False
    data["allow_insecure_upstream_tls"] = False
    return ProxyConfig(data=data)


FIXTURES = Path(__file__).with_name("fixtures")


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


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
        self.assertEqual(response.json()["type"], "message")
        self.assertEqual(response.json()["role"], "assistant")
        self.assertEqual(
            response.json()["content"],
            [{"type": "text", "text": "ok"}],
        )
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


class ConfigFileTests(unittest.TestCase):
    def test_example_config_validates_and_has_codex_adapter_defaults(self) -> None:
        path = Path(__file__).parents[1] / "config.example.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = ProxyConfig.load(path)
        self.assertTrue(cfg.responses_to_chat["enabled"])
        self.assertEqual(raw["model_map"]["openai"]["gpt-5.5"], "gpt-5.5")
        self.assertEqual(raw["model_map"]["openai"]["gpt-5.4"], "gpt-5.4")
        self.assertTrue(raw["compat"]["openai"]["responses_to_chat"]["enabled"])
        self.assertEqual(cfg.max_request_body_bytes, 32 * 1024 * 1024)
        self.assertEqual(cfg.data["http_client"]["max_connections"], 100)

    def test_local_config_keeps_both_codex_aliases_when_present(self) -> None:
        path = Path(__file__).parents[1] / "config.yaml"
        if not path.exists():
            self.skipTest("ignored local config.yaml is not present in this worktree")
        cfg = ProxyConfig.load(path)
        self.assertIn("gpt-5.5", cfg.data["model_map"]["openai"])
        self.assertIn("gpt-5.4", cfg.data["model_map"]["openai"])
        self.assertTrue(cfg.responses_to_chat["enabled"])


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


class ResponsesRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.compat = deepcopy(DEFAULT_CONFIG["compat"]["openai"]["responses_to_chat"])

    def test_codex_text_fixture_maps_model_messages_and_parameters(self) -> None:
        body = load_fixture("codex_text_request.json")
        original = deepcopy(body)

        chat_body, context = responses_to_chat_request(
            body,
            {"gpt-5.5": "third-party-coder"},
            self.compat,
        )

        self.assertEqual(body, original)
        self.assertEqual(chat_body["model"], "third-party-coder")
        self.assertEqual(context.client_model, "gpt-5.5")
        self.assertEqual(context.upstream_model, "third-party-coder")
        self.assertTrue(context.stream)
        self.assertEqual(
            chat_body["messages"][0],
            {"role": "system", "content": "You are a coding assistant."},
        )
        self.assertEqual(chat_body["messages"][1]["role"], "system")
        self.assertEqual(chat_body["messages"][2]["role"], "user")
        self.assertEqual(chat_body["reasoning_effort"], "xhigh")
        self.assertEqual(chat_body["max_completion_tokens"], 4096)
        self.assertEqual(chat_body["verbosity"], "low")
        self.assertTrue(chat_body["parallel_tool_calls"])
        self.assertTrue(chat_body["stream"])
        self.assertNotIn("store", chat_body)
        self.assertNotIn("prompt_cache_key", chat_body)
        self.assertNotIn("include", chat_body)
        self.assertNotIn("client_metadata", chat_body)
        self.assertNotIn("response_format", chat_body)

    def test_string_input_becomes_user_message(self) -> None:
        chat_body, _ = responses_to_chat_request(
            {"model": "gpt-5.4", "input": "hello"},
            {},
            self.compat,
        )
        self.assertEqual(chat_body["messages"], [{"role": "user", "content": "hello"}])
        self.assertFalse(chat_body["stream"])

    def test_output_text_history_becomes_assistant_text(self) -> None:
        body = {
            "model": "gpt-5.5",
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "previous answer"}],
                }
            ],
        }
        chat_body, _ = responses_to_chat_request(body, {}, self.compat)
        self.assertEqual(
            chat_body["messages"],
            [{"role": "assistant", "content": "previous answer"}],
        )

    def test_url_image_becomes_chat_image_url_part(self) -> None:
        body = {
            "model": "gpt-5.5",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "inspect"},
                        {"type": "input_image", "image_url": "https://images.test/a.png", "detail": "high"},
                    ],
                }
            ],
        }
        chat_body, _ = responses_to_chat_request(body, {}, self.compat)
        self.assertEqual(
            chat_body["messages"][0]["content"],
            [
                {"type": "text", "text": "inspect"},
                {"type": "image_url", "image_url": {"url": "https://images.test/a.png", "detail": "high"}},
            ],
        )

    def test_effort_can_be_remapped_or_removed(self) -> None:
        body = {"model": "gpt-5.5", "input": "hello", "reasoning": {"effort": "xhigh"}}
        remapped = deepcopy(self.compat)
        remapped["reasoning_effort_map"]["xhigh"] = "high"
        chat_body, _ = responses_to_chat_request(body, {}, remapped)
        self.assertEqual(chat_body["reasoning_effort"], "high")

        removed = deepcopy(self.compat)
        removed["reasoning_effort_map"]["xhigh"] = None
        chat_body, _ = responses_to_chat_request(body, {}, removed)
        self.assertNotIn("reasoning_effort", chat_body)

    def test_text_formats_map_exactly(self) -> None:
        cases = [
            (
                {"type": "json_object"},
                {"type": "json_object"},
            ),
            (
                {
                    "type": "json_schema",
                    "name": "result",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": True,
                    "description": "Result envelope",
                },
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "result",
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                        "strict": True,
                        "description": "Result envelope",
                    },
                },
            ),
        ]
        for response_format, expected in cases:
            with self.subTest(response_format=response_format):
                chat_body, _ = responses_to_chat_request(
                    {"model": "gpt-5.5", "input": "hello", "text": {"format": response_format}},
                    {},
                    self.compat,
                )
                self.assertEqual(chat_body["response_format"], expected)

    def test_reasoning_history_and_unknown_metadata_are_dropped(self) -> None:
        body = {
            "model": "gpt-5.5",
            "input": [
                {"type": "reasoning", "encrypted_content": "sensitive", "summary": []},
                {"type": "message", "role": "user", "content": "hello"},
            ],
            "include": ["reasoning.encrypted_content"],
            "client_metadata": {"trace": "drop-me"},
        }
        chat_body, _ = responses_to_chat_request(body, {}, self.compat)
        self.assertEqual(chat_body["messages"], [{"role": "user", "content": "hello"}])
        self.assertNotIn("include", chat_body)
        self.assertNotIn("client_metadata", chat_body)

    def test_optional_passthrough_flags_are_respected(self) -> None:
        compat = deepcopy(self.compat)
        compat.update(
            {
                "send_stream_options": True,
                "pass_store": True,
                "pass_prompt_cache_key": True,
            }
        )
        chat_body, _ = responses_to_chat_request(
            {
                "model": "gpt-5.5",
                "input": "hello",
                "stream": True,
                "store": False,
                "prompt_cache_key": "cache-key",
            },
            {},
            compat,
        )
        self.assertEqual(chat_body["stream_options"], {"include_usage": True})
        self.assertFalse(chat_body["store"])
        self.assertEqual(chat_body["prompt_cache_key"], "cache-key")

    def test_stateful_fields_are_rejected_even_when_null(self) -> None:
        for field in ("previous_response_id", "conversation"):
            with self.subTest(field=field):
                with self.assertRaises(AdapterError) as caught:
                    responses_to_chat_request(
                        {"model": "gpt-5.5", "input": "hello", field: None},
                        {},
                        self.compat,
                    )
                self.assertEqual(caught.exception.param, field)

    def test_background_generation_is_rejected(self) -> None:
        with self.assertRaises(AdapterError) as caught:
            responses_to_chat_request(
                {"model": "gpt-5.5", "input": "hello", "background": True},
                {},
                self.compat,
            )
        self.assertEqual(caught.exception.param, "background")

    def test_invalid_or_unrepresentable_fields_have_precise_params(self) -> None:
        cases = [
            ({"input": "hello"}, "model"),
            ({"model": "gpt-5.5", "input": "hello", "text": {"format": {"type": "xml"}}}, "text.format.type"),
            (
                {"model": "gpt-5.5", "input": "hello", "text": {"format": {"type": "json_schema", "name": "x"}}},
                "text.format.schema",
            ),
            (
                {
                    "model": "gpt-5.5",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_image", "file_id": "file_123"}],
                        }
                    ],
                },
                "input[0].content[0].image_url",
            ),
        ]
        for body, param in cases:
            with self.subTest(param=param):
                with self.assertRaises(AdapterError) as caught:
                    responses_to_chat_request(body, {}, self.compat)
                self.assertEqual(caught.exception.param, param)

    def test_empty_tools_are_omitted(self) -> None:
        chat_body, _ = responses_to_chat_request(
            {"model": "gpt-5.5", "input": "hello", "tools": []},
            {},
            self.compat,
        )
        self.assertNotIn("tools", chat_body)


class ToolConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.compat = deepcopy(DEFAULT_CONFIG["compat"]["openai"]["responses_to_chat"])

    def test_function_definition_call_output_and_choice_round_trip(self) -> None:
        body = load_fixture("function_round_trip.json")
        chat_body, context = responses_to_chat_request(body, {}, self.compat)

        self.assertEqual(
            chat_body["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "description": "Run a command",
                        "parameters": body["tools"][0]["parameters"],
                        "strict": False,
                    },
                }
            ],
        )
        self.assertEqual(
            chat_body["tool_choice"],
            {"type": "function", "function": {"name": "exec_command"}},
        )
        self.assertEqual(context.tool_kinds["exec_command"], "function")
        self.assertEqual(chat_body["messages"][1]["role"], "assistant")
        self.assertEqual(
            chat_body["messages"][1]["tool_calls"],
            [
                {
                    "id": "call_fn",
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": "{\"cmd\":\"pwd\"}"},
                }
            ],
        )
        self.assertEqual(
            chat_body["messages"][2],
            {"role": "tool", "tool_call_id": "call_fn", "content": "/tmp/project"},
        )

    def test_custom_tool_uses_required_input_wrapper_and_unambiguous_history(self) -> None:
        body = load_fixture("custom_round_trip.json")
        chat_body, context = responses_to_chat_request(body, {}, self.compat)

        function = chat_body["tools"][0]["function"]
        self.assertEqual(function["name"], "apply_patch")
        self.assertIn('Original custom tool format: {"type":"text"}', function["description"])
        self.assertEqual(
            function["parameters"],
            {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            },
        )
        self.assertEqual(context.tool_kinds["apply_patch"], "custom")
        self.assertEqual(
            chat_body["tool_choice"],
            {"type": "function", "function": {"name": "apply_patch"}},
        )
        self.assertEqual(
            chat_body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            '{"input":"*** Begin Patch\\n*** End Patch"}',
        )
        self.assertEqual(
            chat_body["messages"][1],
            {"role": "tool", "tool_call_id": "call_custom", "content": "Done!"},
        )

    def test_client_tool_search_wrapper_and_dynamic_registration(self) -> None:
        body = load_fixture("tool_search_round_trip.json")
        chat_body, context = responses_to_chat_request(body, {}, self.compat)

        self.assertEqual(len(chat_body["tools"]), 1)
        wrapper = chat_body["tools"][0]["function"]
        self.assertEqual(wrapper["name"], "codex_tool_search_proxy")
        self.assertEqual(wrapper["parameters"], body["tools"][0]["parameters"])
        self.assertEqual(
            chat_body["tool_choice"],
            {"type": "function", "function": {"name": "codex_tool_search_proxy"}},
        )
        self.assertEqual(context.tool_kinds["codex_tool_search_proxy"], "tool_search")
        self.assertEqual(context.tool_kinds["dynamic_fn"], "function")
        self.assertEqual(context.tool_kinds["dynamic_custom"], "custom")
        self.assertEqual(
            [tool["function"]["name"] for tool in chat_body["tools"]],
            ["codex_tool_search_proxy"],
        )
        self.assertEqual(
            chat_body["messages"][0]["tool_calls"][0],
            {
                "id": "call_search",
                "type": "function",
                "function": {
                    "name": "codex_tool_search_proxy",
                    "arguments": '{"query":"repository tools"}',
                },
            },
        )
        self.assertEqual(
            chat_body["messages"][1],
            {
                "role": "tool",
                "tool_call_id": "call_search",
                "content": json.dumps(
                    {"execution": "client", "tools": body["input"][1]["tools"]},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        )

    def test_adjacent_assistant_tool_calls_are_aggregated(self) -> None:
        body = {
            "model": "gpt-5.5",
            "tools": [
                {"type": "function", "name": "f", "parameters": {"type": "object"}},
                {"type": "custom", "name": "c", "format": {"type": "text"}},
            ],
            "input": [
                {"type": "function_call", "call_id": "call_f", "name": "f", "arguments": "{}"},
                {"type": "custom_tool_call", "call_id": "call_c", "name": "c", "input": "raw"},
                {"type": "function_call_output", "call_id": "call_f", "output": "f-out"},
                {"type": "custom_tool_call_output", "call_id": "call_c", "output": "c-out"},
            ],
        }
        chat_body, _ = responses_to_chat_request(body, {}, self.compat)
        self.assertEqual(chat_body["messages"][0]["role"], "assistant")
        self.assertEqual(
            [call["id"] for call in chat_body["messages"][0]["tool_calls"]],
            ["call_f", "call_c"],
        )
        self.assertEqual([message["role"] for message in chat_body["messages"]], ["assistant", "tool", "tool"])

    def test_hosted_tools_are_dropped_only_when_not_forced(self) -> None:
        body = {
            "model": "gpt-5.5",
            "input": "hello",
            "tools": [{"type": "web_search", "search_context_size": "medium"}],
            "tool_choice": "auto",
        }
        chat_body, context = responses_to_chat_request(body, {}, self.compat)
        self.assertNotIn("tools", chat_body)
        self.assertNotIn("tool_choice", chat_body)
        self.assertEqual(context.warnings, ["dropped_hosted_tool:web_search"])

        body["tool_choice"] = {"type": "web_search"}
        with self.assertRaises(AdapterError) as caught:
            responses_to_chat_request(body, {}, self.compat)
        self.assertEqual(caught.exception.param, "tool_choice")

    def test_required_choice_rejects_when_no_executable_tool_remains(self) -> None:
        with self.assertRaises(AdapterError) as caught:
            responses_to_chat_request(
                {
                    "model": "gpt-5.5",
                    "input": "hello",
                    "tools": [{"type": "web_search"}],
                    "tool_choice": "required",
                },
                {},
                self.compat,
            )
        self.assertEqual(caught.exception.param, "tool_choice")

    def test_reserved_and_conflicting_names_are_rejected(self) -> None:
        cases = [
            [
                {"type": "function", "name": "codex_tool_search_proxy", "parameters": {}},
            ],
            [
                {"type": "function", "name": "same", "parameters": {}},
                {"type": "custom", "name": "same", "format": {"type": "text"}},
            ],
        ]
        for tools in cases:
            with self.subTest(tools=tools):
                with self.assertRaises(AdapterError) as caught:
                    responses_to_chat_request(
                        {"model": "gpt-5.5", "input": "hello", "tools": tools},
                        {},
                        self.compat,
                    )
                self.assertEqual(caught.exception.param, "tools")


class NonStreamingResponseTests(unittest.TestCase):
    def context(self, **tool_kinds: str) -> ResponsesRequestContext:
        return ResponsesRequestContext(
            client_model="gpt-5.5",
            upstream_model="third-party-coder",
            stream=False,
            tool_kinds=dict(tool_kinds),
        )

    def completion(
        self,
        *,
        content: Any = "hello",
        refusal: Any = None,
        tool_calls: list[dict[str, Any]] | None = None,
        finish_reason: str | None = "stop",
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "id": "chatcmpl_123",
            "object": "chat.completion",
            "created": 1787144000,
            "model": "third-party-coder",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "refusal": refusal,
                        "tool_calls": tool_calls or [],
                    },
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            payload["usage"] = usage
        return payload

    def test_text_and_refusal_become_completed_message_content(self) -> None:
        response = chat_completion_to_response(
            self.completion(content="hello", refusal="cannot reveal hidden data"),
            self.context(),
        )

        self.assertEqual(response["object"], "response")
        self.assertEqual(response["status"], "completed")
        self.assertEqual(response["model"], "gpt-5.5")
        self.assertEqual(response["created_at"], 1787144000)
        self.assertEqual(response["error"], None)
        self.assertEqual(response["incomplete_details"], None)
        message = response["output"][0]
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["status"], "completed")
        self.assertEqual(
            message["content"],
            [
                {"type": "output_text", "text": "hello", "annotations": [], "logprobs": []},
                {"type": "refusal", "refusal": "cannot reveal hidden data"},
            ],
        )

    def test_function_call_preserves_name_arguments_and_call_id(self) -> None:
        tool_call = {
            "id": "call_fn",
            "type": "function",
            "function": {"name": "exec_command", "arguments": '{"cmd":"pwd"}'},
        }
        response = chat_completion_to_response(
            self.completion(content=None, tool_calls=[tool_call], finish_reason="tool_calls"),
            self.context(exec_command="function"),
        )
        item = response["output"][0]
        self.assertEqual(item["type"], "function_call")
        self.assertEqual(item["call_id"], "call_fn")
        self.assertEqual(item["name"], "exec_command")
        self.assertEqual(item["arguments"], '{"cmd":"pwd"}')
        self.assertEqual(item["status"], "completed")

    def test_custom_call_unwraps_input_and_falls_back_to_raw_arguments(self) -> None:
        cases = [
            ('{"input":"patch text"}', "patch text"),
            ("not-json", "not-json"),
            ('{"unexpected":true}', '{"unexpected":true}'),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                response = chat_completion_to_response(
                    self.completion(
                        content=None,
                        tool_calls=[
                            {
                                "id": "call_custom",
                                "type": "function",
                                "function": {"name": "apply_patch", "arguments": arguments},
                            }
                        ],
                        finish_reason="tool_calls",
                    ),
                    self.context(apply_patch="custom"),
                )
                item = response["output"][0]
                self.assertEqual(item["type"], "custom_tool_call")
                self.assertEqual(item["input"], expected)
                self.assertEqual(item["call_id"], "call_custom")

    def test_tool_search_call_uses_exact_client_contract(self) -> None:
        cases = [('{"query":"git"}', {"query": "git"}), ("not-json", "not-json")]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                response = chat_completion_to_response(
                    self.completion(
                        content=None,
                        tool_calls=[
                            {
                                "id": "call_search",
                                "type": "function",
                                "function": {
                                    "name": "codex_tool_search_proxy",
                                    "arguments": arguments,
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                    ),
                    self.context(codex_tool_search_proxy="tool_search"),
                )
                item = response["output"][0]
                self.assertEqual(
                    {key: item[key] for key in ("type", "call_id", "arguments", "execution", "status")},
                    {
                        "type": "tool_search_call",
                        "call_id": "call_search",
                        "arguments": expected,
                        "execution": "client",
                        "status": "completed",
                    },
                )

    def test_missing_ids_timestamp_and_usage_get_valid_compatibility_values(self) -> None:
        payload = self.completion(
            content=None,
            tool_calls=[
                {
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
            finish_reason="tool_calls",
        )
        payload.pop("id")
        payload.pop("created")
        context = self.context(f="function")
        response = chat_completion_to_response(payload, context)

        self.assertTrue(response["id"].startswith("resp_"))
        self.assertIsInstance(response["created_at"], int)
        self.assertTrue(response["output"][0]["id"].startswith("fc_"))
        self.assertTrue(response["output"][0]["call_id"].startswith("call_"))
        self.assertEqual(
            response["usage"],
            {
                "input_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 0,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 0,
            },
        )
        self.assertIn("missing_usage", context.warnings)

    def test_usage_details_are_mapped(self) -> None:
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 7,
            "total_tokens": 17,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
        response = chat_completion_to_response(
            self.completion(usage=usage),
            self.context(),
        )
        self.assertEqual(
            response["usage"],
            {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 3},
                "total_tokens": 17,
            },
        )

    def test_length_and_content_filter_become_incomplete(self) -> None:
        cases = [("length", "max_output_tokens"), ("content_filter", "content_filter")]
        for finish_reason, expected_reason in cases:
            with self.subTest(finish_reason=finish_reason):
                response = chat_completion_to_response(
                    self.completion(finish_reason=finish_reason),
                    self.context(),
                )
                self.assertEqual(response["status"], "incomplete")
                self.assertEqual(response["incomplete_details"], {"reason": expected_reason})

    def test_text_and_tool_calls_are_both_preserved_in_order(self) -> None:
        response = chat_completion_to_response(
            self.completion(
                content="working",
                tool_calls=[
                    {
                        "id": "call_fn",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
                finish_reason="tool_calls",
            ),
            self.context(f="function"),
        )
        self.assertEqual([item["type"] for item in response["output"]], ["message", "function_call"])
        self.assertEqual(response["status"], "completed")

    def test_multiple_choices_use_index_zero_and_warn(self) -> None:
        payload = self.completion(content="zero")
        payload["choices"].append(
            {
                "index": 1,
                "message": {"role": "assistant", "content": "one", "tool_calls": []},
                "finish_reason": "stop",
            }
        )
        context = self.context()
        response = chat_completion_to_response(payload, context)
        self.assertEqual(response["output"][0]["content"][0]["text"], "zero")
        self.assertIn("multiple_choices_ignored", context.warnings)

    def test_tool_kind_loaded_by_search_controls_reconstruction(self) -> None:
        context = self.context(dynamic_custom="custom", dynamic_fn="function")
        response = chat_completion_to_response(
            self.completion(
                content=None,
                tool_calls=[
                    {
                        "id": "call_custom",
                        "type": "function",
                        "function": {"name": "dynamic_custom", "arguments": '{"input":"raw"}'},
                    },
                    {
                        "id": "call_fn",
                        "type": "function",
                        "function": {"name": "dynamic_fn", "arguments": "{}"},
                    },
                ],
                finish_reason="tool_calls",
            ),
            context,
        )
        self.assertEqual(
            [item["type"] for item in response["output"]],
            ["custom_tool_call", "function_call"],
        )


class SSEDecoderTests(unittest.TestCase):
    def test_complete_event_is_decoded(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(
            decoder.feed(b'data: {"ok":true}\n\n'),
            [SSEEvent(data='{"ok":true}')],
        )
        self.assertEqual(decoder.finish(), [])

    def test_every_byte_boundary_and_done_marker_are_supported(self) -> None:
        payload = b"data: one\r\n\r\ndata: [DONE]\r\n\r\n"
        decoder = SSEDecoder()
        events: list[SSEEvent] = []
        for byte in payload:
            events.extend(decoder.feed(bytes([byte])))
        events.extend(decoder.finish())
        self.assertEqual(events, [SSEEvent(data="one"), SSEEvent(data="[DONE]")])

    def test_comments_heartbeats_and_unknown_fields_are_ignored(self) -> None:
        decoder = SSEDecoder()
        events = decoder.feed(
            b": heartbeat\n\nretry: 1000\nunknown: ignored\n\ndata: value\n\n"
        )
        self.assertEqual(events, [SSEEvent(data="value")])

    def test_multiline_data_event_and_fields_are_preserved(self) -> None:
        decoder = SSEDecoder()
        events = decoder.feed(
            b"id: event-7\nevent: custom\ndata: first\ndata: second\ndata:\n\n"
        )
        self.assertEqual(
            events,
            [SSEEvent(data="first\nsecond\n", event="custom", event_id="event-7")],
        )

    def test_empty_data_field_is_a_real_event(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data:\n\n"), [SSEEvent(data="")])

    def test_finish_dispatches_final_event_without_blank_line(self) -> None:
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"event: tail\ndata: final"), [])
        self.assertEqual(
            decoder.finish(),
            [SSEEvent(data="final", event="tail")],
        )

    def test_invalid_utf8_in_completed_event_is_rejected(self) -> None:
        decoder = SSEDecoder()
        with self.assertRaisesRegex(AdapterError, "UTF-8"):
            decoder.feed(b"data: \xff\n\n")


def fixed_id_factory() -> Callable[[str], str]:
    counts: dict[str, int] = {}

    def create(prefix: str) -> str:
        counts[prefix] = counts.get(prefix, 0) + 1
        return f"{prefix}_fixed_{counts[prefix]}"

    return create


def parse_translated_chunks(chunks: list[bytes]) -> list[dict[str, Any]]:
    decoder = SSEDecoder()
    events: list[dict[str, Any]] = []
    for chunk in chunks:
        for event in decoder.feed(chunk):
            events.append(json.loads(event.data))
    for event in decoder.finish():
        events.append(json.loads(event.data))
    return events


def chat_sse_event(payload: Any) -> SSEEvent:
    if payload == "[DONE]":
        return SSEEvent(data="[DONE]")
    return SSEEvent(data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


class ResponsesStreamTests(unittest.TestCase):
    def context(self, **tool_kinds: str) -> ResponsesRequestContext:
        return ResponsesRequestContext(
            client_model="gpt-5.5",
            upstream_model="mapped-model",
            stream=True,
            tool_kinds=dict(tool_kinds),
        )

    def translate_bytes(
        self,
        data: bytes,
        split: int | None = None,
        *,
        context: ResponsesRequestContext | None = None,
    ) -> list[dict[str, Any]]:
        decoder = SSEDecoder()
        translator = ResponsesStreamTranslator(
            context or self.context(),
            id_factory=fixed_id_factory(),
        )
        output: list[bytes] = []
        chunks = [data] if split is None else [data[:split], data[split:]]
        for chunk in chunks:
            for event in decoder.feed(chunk):
                output.extend(translator.translate(event))
        for event in decoder.finish():
            output.extend(translator.translate(event))
        return parse_translated_chunks(output)

    def translate_payloads_wire(
        self,
        payloads: list[Any],
        *,
        context: ResponsesRequestContext | None = None,
    ) -> bytes:
        translator = ResponsesStreamTranslator(
            context or self.context(),
            id_factory=fixed_id_factory(),
        )
        return b"".join(
            wire
            for payload in payloads
            for wire in translator.translate(chat_sse_event(payload))
        )

    def test_canonical_streams_match_golden_wire_contract(self) -> None:
        text_data = (FIXTURES / "chat_text_stream.sse").read_bytes()
        decoder = SSEDecoder()
        text_translator = ResponsesStreamTranslator(
            self.context(),
            id_factory=fixed_id_factory(),
        )
        text_wire: list[bytes] = []
        for event in decoder.feed(text_data):
            text_wire.extend(text_translator.translate(event))
        for event in decoder.finish():
            text_wire.extend(text_translator.translate(event))
        self.assertEqual(
            b"".join(text_wire),
            (FIXTURES / "responses_text_stream.sse").read_bytes(),
        )

        function_payloads = [
            {
                "id": "chatcmpl_fn",
                "created": 2,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "id": "call_fn",
                        "function": {"name": "f", "arguments": '{"x":'},
                    }]},
                    "finish_reason": None,
                }],
            },
            {
                "id": "chatcmpl_fn",
                "created": 2,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "function": {"arguments": "1}"},
                    }]},
                    "finish_reason": "tool_calls",
                }],
            },
            "[DONE]",
        ]
        self.assertEqual(
            self.translate_payloads_wire(
                function_payloads,
                context=self.context(f="function"),
            ),
            (FIXTURES / "responses_function_stream.sse").read_bytes(),
        )

        custom_payloads = [
            {
                "id": "chatcmpl_custom",
                "created": 3,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "id": "call_custom",
                        "function": {
                            "name": "apply_patch",
                            "arguments": '{"input":"pa',
                        },
                    }]},
                    "finish_reason": None,
                }],
            },
            {
                "id": "chatcmpl_custom",
                "created": 3,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "function": {"arguments": 'tch"}'},
                    }]},
                    "finish_reason": "tool_calls",
                }],
            },
            "[DONE]",
        ]
        self.assertEqual(
            self.translate_payloads_wire(
                custom_payloads,
                context=self.context(apply_patch="custom"),
            ),
            (FIXTURES / "responses_custom_stream.sse").read_bytes(),
        )

        tool_search_payloads = [
            {
                "id": "chatcmpl_search",
                "created": 4,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "function": {
                            "name": "codex_tool_search_proxy",
                            "arguments": '{"query":"tools"}',
                        },
                    }]},
                    "finish_reason": None,
                }],
            },
            "[DONE]",
        ]
        self.assertEqual(
            self.translate_payloads_wire(
                tool_search_payloads,
                context=self.context(codex_tool_search_proxy="tool_search"),
            ),
            (FIXTURES / "responses_tool_search_stream.sse").read_bytes(),
        )

    def test_text_stream_has_exact_event_order_and_waits_for_done(self) -> None:
        data = (FIXTURES / "chat_text_stream.sse").read_bytes()
        baseline = self.translate_bytes(data)
        for split in range(len(data) + 1):
            with self.subTest(split=split):
                self.assertEqual(self.translate_bytes(data, split), baseline)

        self.assertEqual(
            [event["type"] for event in baseline],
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
            ],
        )
        self.assertEqual([event["sequence_number"] for event in baseline], list(range(len(baseline))))
        self.assertEqual(
            [event["delta"] for event in baseline if event["type"] == "response.output_text.delta"],
            ["hel", "lo"],
        )
        item_ids = {
            event["item_id"]
            for event in baseline
            if "item_id" in event
        }
        item_ids.update(
            event["item"]["id"]
            for event in baseline
            if event["type"] in {"response.output_item.added", "response.output_item.done"}
        )
        self.assertEqual(item_ids, {"msg_fixed_1"})
        completed = baseline[-1]["response"]
        self.assertEqual(completed["model"], "gpt-5.5")
        self.assertEqual(completed["output"][0]["content"][0]["text"], "hello")
        self.assertEqual(completed["usage"]["input_tokens_details"]["cached_tokens"], 3)
        self.assertEqual(completed["usage"]["output_tokens_details"]["reasoning_tokens"], 1)

        decoder = SSEDecoder()
        translator = ResponsesStreamTranslator(self.context(), id_factory=fixed_id_factory())
        before_done: list[bytes] = []
        prefix, done = data.rsplit(b"data: [DONE]", 1)
        for event in decoder.feed(prefix):
            before_done.extend(translator.translate(event))
        self.assertNotIn(
            "response.completed",
            [event["type"] for event in parse_translated_chunks(before_done)],
        )
        for event in decoder.feed(b"data: [DONE]" + done):
            before_done.extend(translator.translate(event))
        self.assertEqual(parse_translated_chunks(before_done)[-1]["type"], "response.completed")

    def test_missing_stream_usage_uses_zero_compatibility_shape(self) -> None:
        payloads = [
            {
                "id": "chatcmpl_zero",
                "created": 1,
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl_zero",
                "created": 1,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            "[DONE]",
        ]
        translator = ResponsesStreamTranslator(self.context(), id_factory=fixed_id_factory())
        chunks = [wire for payload in payloads for wire in translator.translate(chat_sse_event(payload))]
        self.assertEqual(parse_translated_chunks(chunks)[-1]["response"]["usage"], {
            "input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        })

    def test_interleaved_function_and_custom_calls_keep_independent_state(self) -> None:
        payloads = [
            {
                "id": "chatcmpl_tools",
                "created": 2,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_fn", "function": {"name": "f", "arguments": '{"x":'}},
                                {"index": 1, "id": "call_custom", "function": {"name": "c", "arguments": '{"input":"pa'}},
                            ]
                        },
                        "finish_reason": None,
                    },
                    {
                        "index": 1,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_g", "function": {"name": "g", "arguments": "{"}}
                            ]
                        },
                        "finish_reason": None,
                    },
                ],
            },
            {
                "id": "chatcmpl_tools",
                "created": 2,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": "1}"}},
                                {"index": 1, "function": {"arguments": "tch\"}"}},
                            ]
                        },
                        "finish_reason": "tool_calls",
                    },
                    {
                        "index": 1,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
                        "finish_reason": "tool_calls",
                    },
                ],
            },
            "[DONE]",
        ]
        translator = ResponsesStreamTranslator(
            self.context(f="function", c="custom", g="function"),
            id_factory=fixed_id_factory(),
        )
        chunks = [wire for payload in payloads for wire in translator.translate(chat_sse_event(payload))]
        events = parse_translated_chunks(chunks)

        function_deltas = [
            event["delta"]
            for event in events
            if event["type"] == "response.function_call_arguments.delta"
        ]
        self.assertEqual(function_deltas, ['{"x":', "{", "1}", "}"])
        custom_events = [event for event in events if event["type"].startswith("response.custom_tool_call_input")]
        self.assertEqual([event["type"] for event in custom_events], [
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
        ])
        self.assertEqual(custom_events[0]["delta"], "patch")
        self.assertEqual(custom_events[1]["input"], "patch")
        terminal_types = [item["type"] for item in events[-1]["response"]["output"]]
        self.assertEqual(terminal_types, ["function_call", "custom_tool_call", "function_call"])
        self.assertEqual(len({item["id"] for item in events[-1]["response"]["output"]}), 3)

    def test_tool_search_has_only_item_added_and_done_events(self) -> None:
        payloads = [
            {
                "id": "chatcmpl_search",
                "created": 3,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "codex_tool_search_proxy",
                                        "arguments": '{"query":"tools"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            "[DONE]",
        ]
        translator = ResponsesStreamTranslator(
            self.context(codex_tool_search_proxy="tool_search"),
            id_factory=fixed_id_factory(),
        )
        chunks = [wire for payload in payloads for wire in translator.translate(chat_sse_event(payload))]
        events = parse_translated_chunks(chunks)
        item_events = [event for event in events if "output_item" in event["type"]]
        self.assertEqual(
            [event["type"] for event in item_events],
            ["response.output_item.added", "response.output_item.done"],
        )
        added = item_events[0]["item"]
        done = item_events[1]["item"]
        self.assertEqual(added["arguments"], {})
        self.assertEqual(added["status"], "in_progress")
        self.assertEqual(done["arguments"], {"query": "tools"})
        self.assertEqual(done["execution"], "client")
        self.assertEqual(done["call_id"], added["call_id"])

    def test_mixed_text_and_tool_calls_preserve_output_order(self) -> None:
        payloads = [
            {
                "id": "chatcmpl_mixed",
                "created": 4,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "checking",
                            "tool_calls": [
                                {"index": 0, "id": "call_f", "function": {"name": "f", "arguments": "{}"}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
            "[DONE]",
        ]
        translator = ResponsesStreamTranslator(
            self.context(f="function"),
            id_factory=fixed_id_factory(),
        )
        chunks = [wire for payload in payloads for wire in translator.translate(chat_sse_event(payload))]
        events = parse_translated_chunks(chunks)
        self.assertEqual(
            [item["type"] for item in events[-1]["response"]["output"]],
            ["message", "function_call"],
        )

    def test_invalid_data_upstream_error_silent_eof_and_iterator_error_fail(self) -> None:
        cases: list[tuple[str, Callable[[ResponsesStreamTranslator], list[bytes]]]] = [
            ("invalid-json", lambda translator: translator.translate(SSEEvent(data="not-json"))),
            (
                "upstream-error",
                lambda translator: translator.translate(
                    chat_sse_event({"error": {"message": "bad upstream", "type": "server_error", "code": "bad"}})
                ),
            ),
            (
                "silent-eof",
                lambda translator: translator.translate(
                    chat_sse_event({"created": 5, "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]})
                ) + translator.finish(),
            ),
            (
                "iterator-error",
                lambda translator: translator.translate(
                    chat_sse_event({"created": 5, "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]})
                ) + translator.finish(RuntimeError("disconnected")),
            ),
        ]
        for name, produce in cases:
            with self.subTest(name=name):
                translator = ResponsesStreamTranslator(self.context(), id_factory=fixed_id_factory())
                events = parse_translated_chunks(produce(translator))
                self.assertEqual(events[-2]["type"], "error")
                self.assertEqual(events[-1]["type"], "response.failed")
                self.assertNotIn("response.completed", [event["type"] for event in events])
                self.assertEqual(
                    [event["sequence_number"] for event in events],
                    list(range(len(events))),
                )

    def test_tool_call_without_name_fails_once_without_recursive_finalization(self) -> None:
        translator = ResponsesStreamTranslator(self.context(), id_factory=fixed_id_factory())
        first = translator.translate(
            chat_sse_event(
                {
                    "id": "chatcmpl_missing_name",
                    "created": 6,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": "{}"}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            )
        )

        events = parse_translated_chunks(
            first + translator.translate(chat_sse_event("[DONE]"))
        )
        self.assertEqual(events[-2]["type"], "error")
        self.assertEqual(events[-2]["code"], "invalid_upstream_sse")
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertNotIn("response.completed", [event["type"] for event in events])

    def test_length_finish_emits_incomplete_terminal_event(self) -> None:
        translator = ResponsesStreamTranslator(self.context(), id_factory=fixed_id_factory())
        chunks = translator.translate(
            chat_sse_event(
                {
                    "created": 6,
                    "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}],
                }
            )
        )
        chunks.extend(translator.translate(chat_sse_event("[DONE]")))
        events = parse_translated_chunks(chunks)
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual(events[-1]["response"]["status"], "incomplete")
        self.assertEqual(
            events[-1]["response"]["incomplete_details"],
            {"reason": "max_output_tokens"},
        )


class NonStreamingAdapterIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def completion(self) -> dict[str, Any]:
        return {
            "id": "chatcmpl_adapter",
            "object": "chat.completion",
            "created": 1787144000,
            "model": "third-party-coder",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "total_tokens": 3,
            },
        }

    async def test_both_responses_entries_adapt_to_one_canonical_chat_path(self) -> None:
        for path in ("/v1/responses", "/openai/v1/responses"):
            with self.subTest(path=path):
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        json=self.completion(),
                        request=request,
                    )
                )
                cfg = test_config(
                    upstreams={
                        "openai": {
                            "base_url": "https://upstream.test/v1",
                            "api_key": "upstream-secret",
                        }
                    },
                    model_map={"openai": {"gpt-5.5": "third-party-coder"}},
                )
                app = build_app(cfg, pool=pool)
                body = {**load_fixture("codex_text_request.json"), "stream": False}
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://proxy.test",
                ) as client:
                    response = await client.post(
                        path,
                        json=body,
                        headers={"authorization": "Bearer client-secret"},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(pool.requests), 1)
                upstream_request = pool.requests[0]
                self.assertEqual(upstream_request.url.path, "/v1/chat/completions")
                self.assertNotIn("/v1/v1/", str(upstream_request.url))
                upstream_body = json.loads(upstream_request.content)
                self.assertEqual(upstream_body["model"], "third-party-coder")
                self.assertEqual(upstream_body["messages"][0]["role"], "system")
                self.assertEqual(
                    upstream_request.headers["authorization"],
                    "Bearer upstream-secret",
                )
                self.assertEqual(upstream_request.headers["x-api-key"], "upstream-secret")
                payload = response.json()
                self.assertEqual(payload["object"], "response")
                self.assertEqual(payload["model"], "gpt-5.5")
                self.assertEqual(payload["output"][0]["content"][0]["text"], "hello")
                await pool.aclose()

    async def test_incoming_auth_is_forwarded_when_no_upstream_key_is_configured(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(200, json=self.completion(), request=request)
        )
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            response = await client.post(
                "/openai/responses",
                json={"model": "gpt-5.5", "input": "hi", "stream": False},
                headers={
                    "authorization": "Bearer client-token",
                    "x-api-key": "client-x-key",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(pool.requests[0].headers["authorization"], "Bearer client-token")
        self.assertEqual(pool.requests[0].headers["x-api-key"], "client-x-key")
        await pool.aclose()

    async def test_adapter_validation_errors_use_openai_error_shape(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(500, request=request)
        )
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            response = await client.post("/v1/responses", json={"input": "missing model"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {
            "error": {
                "message": "model is required",
                "type": "invalid_request_error",
                "param": "model",
                "code": None,
            }
        })
        self.assertEqual(pool.requests, [])
        await pool.aclose()


class StreamingAdapterIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def stream_pool(
        self,
        stream: GatedAsyncByteStream,
        *,
        status_code: int = 200,
    ) -> RecordingPool:
        return RecordingPool(
            lambda request: httpx.Response(
                status_code,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )
        )

    def stream_body(self) -> dict[str, Any]:
        return {"model": "gpt-5.5", "input": "stream it", "stream": True}

    async def test_both_entries_stream_before_upstream_finishes_and_close_once(self) -> None:
        chat_wire = (FIXTURES / "chat_text_stream.sse").read_bytes()
        first_end = chat_wire.index(b"\n\n") + 2
        for path in ("/v1/responses", "/openai/v1/responses"):
            with self.subTest(path=path):
                stream = GatedAsyncByteStream(
                    [chat_wire[:first_end], chat_wire[first_end:first_end + 31], chat_wire[first_end + 31:]],
                    gate_after_first=True,
                )
                pool = self.stream_pool(stream)
                app = build_app(test_config(), pool=pool)
                exchange = DirectASGIExchange(path, self.stream_body())
                task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))

                await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
                await asyncio.wait_for(stream.blocked.wait(), timeout=2)
                self.assertFalse(stream.gate.is_set())
                self.assertTrue(stream.iteration_started)
                self.assertFalse(stream.closed_before_iteration)
                self.assertEqual(stream.close_calls, 0)
                self.assertTrue(
                    any(
                        message["type"] == "http.response.body"
                        and message.get("more_body") is True
                        for message in exchange.messages
                    )
                )

                stream.gate.set()
                await asyncio.wait_for(task, timeout=2)
                self.assertEqual(exchange.status_code, 200)
                self.assertTrue(
                    exchange.response_headers[b"content-type"].startswith(b"text/event-stream")
                )
                events = parse_translated_chunks([exchange.response_body])
                expected_events = parse_translated_chunks([
                    (FIXTURES / "responses_text_stream.sse").read_bytes()
                ])
                self.assertEqual(
                    [event["type"] for event in events],
                    [event["type"] for event in expected_events],
                )
                self.assertEqual(events[-1]["response"]["model"], "gpt-5.5")
                self.assertEqual(
                    events[-1]["response"]["output"][0]["content"][0]["text"],
                    "hello",
                )
                self.assertEqual(stream.close_calls, 1)
                await pool.aclose()

    async def test_client_cancellation_closes_gated_upstream_once(self) -> None:
        chat_wire = (FIXTURES / "chat_text_stream.sse").read_bytes()
        first_end = chat_wire.index(b"\n\n") + 2
        stream = GatedAsyncByteStream(
            [chat_wire[:first_end], chat_wire[first_end:]],
            gate_after_first=True,
        )
        pool = self.stream_pool(stream)
        app = build_app(test_config(), pool=pool)
        exchange = DirectASGIExchange("/v1/responses", self.stream_body())
        task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))

        await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
        await asyncio.wait_for(stream.blocked.wait(), timeout=2)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

        self.assertEqual(stream.close_calls, 1)
        self.assertFalse(stream.closed_before_iteration)
        await pool.aclose()

    async def test_translator_failure_closes_once_and_emits_failed_terminal(self) -> None:
        stream = GatedAsyncByteStream([b"data: not-json\n\n"])
        pool = self.stream_pool(stream)
        app = build_app(test_config(), pool=pool)
        exchange = DirectASGIExchange("/openai/v1/responses", self.stream_body())

        await asyncio.wait_for(
            app(exchange.scope, exchange.receive, exchange.send),
            timeout=2,
        )

        events = parse_translated_chunks([exchange.response_body])
        self.assertEqual([event["type"] for event in events], ["error", "response.failed"])
        self.assertEqual(stream.close_calls, 1)
        self.assertFalse(stream.closed_before_iteration)
        await pool.aclose()

    async def test_non_success_upstream_status_is_preserved_without_reading_body(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(
                429,
                content=b"diagnostic body deferred until bounded error task",
                request=request,
            )
        )
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            response = await client.post(
                "/v1/responses",
                json={"model": "gpt-5.5", "input": "hi", "stream": False},
            )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["error"]["type"], "upstream_error")
        await pool.aclose()

    async def test_disabled_adapter_directly_proxies_responses_to_openai(self) -> None:
        for path in ("/v1/responses", "/openai/responses"):
            with self.subTest(path=path):
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        json={"object": "response", "status": "completed", "output": []},
                        request=request,
                    )
                )
                cfg = test_config(
                    upstreams={"openai": {"base_url": "https://upstream.test/v1"}},
                    compat={"openai": {"responses_to_chat": {"enabled": False}}},
                )
                app = build_app(cfg, pool=pool)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://proxy.test",
                ) as client:
                    response = await client.post(
                        path,
                        json={"model": "gpt-5.5", "input": "direct", "stream": False},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(pool.requests[0].url.path, "/v1/responses")
                self.assertEqual(json.loads(pool.requests[0].content)["input"], "direct")
                await pool.aclose()

    async def test_unsupported_responses_methods_and_suboperations_are_not_misrouted(self) -> None:
        pool = RecordingPool(lambda request: httpx.Response(599, request=request))
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            for path in ("/v1/responses", "/openai/v1/responses", "/openai/responses"):
                response = await client.get(path)
                self.assertEqual(response.status_code, 405, path)
            for path in (
                "/v1/responses/resp_1",
                "/openai/v1/responses/resp_1/cancel",
                "/openai/responses/resp_1/input_items",
            ):
                response = await client.post(path)
                self.assertEqual(response.status_code, 501, path)

        self.assertEqual(pool.requests, [])
        await pool.aclose()


def successful_chat_sse(text: str = "ok") -> bytes:
    return (
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl_retry",
                "created": 1787144000,
                "choices": [{
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                }],
            },
            separators=(",", ":"),
        )
        + "\n\n"
        + "data: "
        + json.dumps(
            {
                "id": "chatcmpl_retry",
                "created": 1787144000,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }],
            },
            separators=(",", ":"),
        )
        + "\n\ndata: [DONE]\n\n"
    ).encode()


class AdapterErrorTests(unittest.IsolatedAsyncioTestCase):
    async def request_with_pool(
        self,
        pool: RecordingPool,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        app = build_app(test_config(), pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            return await client.post(
                "/v1/responses",
                json={"model": "gpt-5.5", "input": "safe prompt", "stream": stream},
            )

    async def test_structured_400_and_422_errors_preserve_openai_fields(self) -> None:
        for status_code in (400, 422):
            with self.subTest(status_code=status_code):
                upstream_error = {
                    "error": {
                        "message": "temperature is not supported",
                        "type": "invalid_request_error",
                        "code": "unsupported_parameter",
                        "param": "temperature",
                    }
                }
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        status_code,
                        json=upstream_error,
                        request=request,
                    )
                )
                response = await self.request_with_pool(pool)
                self.assertEqual(response.status_code, status_code)
                self.assertEqual(response.json(), upstream_error)
                self.assertEqual(len(pool.requests), 1)
                await pool.aclose()

    async def test_large_non_json_error_is_bounded_closed_and_redacted(self) -> None:
        authorization_canary = "Bearer never-reflect-this"
        api_key_canary = "x-api-key-never-reflect-this"
        prompt_canary = "prompt-never-reflect-this"
        stream = GatedAsyncByteStream([
            b"x" * (32 * 1024),
            b"y" * (32 * 1024),
            b"z",
            (authorization_canary + api_key_canary + prompt_canary).encode(),
        ])
        pool = RecordingPool(
            lambda request: httpx.Response(
                502,
                headers={"content-type": "text/plain"},
                stream=stream,
                request=request,
            )
        )
        response = await self.request_with_pool(pool)
        rendered = response.text

        self.assertEqual(response.status_code, 502)
        self.assertIn("truncated", rendered.lower())
        self.assertNotIn(authorization_canary, rendered)
        self.assertNotIn(api_key_canary, rendered)
        self.assertNotIn(prompt_canary, rendered)
        self.assertEqual(stream.yield_count, 3)
        self.assertEqual(stream.close_calls, 1)
        await pool.aclose()

    async def test_auth_rate_limit_server_and_timeout_failures_never_retry(self) -> None:
        for status_code in (401, 403, 429, 500, 503):
            with self.subTest(status_code=status_code):
                pool = RecordingPool(
                    lambda request, status=status_code: httpx.Response(
                        status,
                        json={"error": {"message": "no retry", "param": "verbosity"}},
                        request=request,
                    )
                )
                response = await self.request_with_pool(pool)
                self.assertEqual(response.status_code, status_code)
                self.assertEqual(len(pool.requests), 1)
                await pool.aclose()

        timeout_pool = RecordingPool(
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("timed out", request=request))
        )
        response = await self.request_with_pool(timeout_pool)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(len(timeout_pool.requests), 1)
        await timeout_pool.aclose()

    async def test_stream_request_upstream_error_is_json_before_any_sse_start(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(
                429,
                json={"error": {"message": "slow down", "type": "rate_limit_error"}},
                request=request,
            )
        )
        response = await self.request_with_pool(pool, stream=True)
        self.assertEqual(response.status_code, 429)
        self.assertTrue(response.headers["content-type"].startswith("application/json"))
        self.assertFalse(response.headers["content-type"].startswith("text/event-stream"))
        await pool.aclose()


class CompatibilityRetryTests(unittest.IsolatedAsyncioTestCase):
    optional_fields = (
        "verbosity",
        "reasoning_effort",
        "parallel_tool_calls",
        "stream_options",
        "store",
        "prompt_cache_key",
    )

    def config(self, *, retry: bool = True) -> ProxyConfig:
        return test_config(
            compat={
                "openai": {
                    "responses_to_chat": {
                        "retry_without_unsupported_optional_fields": retry,
                        "send_stream_options": True,
                        "pass_store": True,
                        "pass_prompt_cache_key": True,
                    }
                }
            }
        )

    def body(self) -> dict[str, Any]:
        return {
            "model": "gpt-5.5",
            "input": "retry safely",
            "stream": True,
            "reasoning": {"effort": "high"},
            "text": {"verbosity": "low"},
            "parallel_tool_calls": True,
            "store": False,
            "prompt_cache_key": "cache-key",
        }

    async def post(self, cfg: ProxyConfig, pool: RecordingPool) -> httpx.Response:
        app = build_app(cfg, pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            return await client.post("/v1/responses", json=self.body())

    async def test_each_exact_optional_field_retries_once_for_400_and_422(self) -> None:
        for status_code in (400, 422):
            for field in self.optional_fields:
                with self.subTest(status_code=status_code, field=field):
                    responses: list[httpx.Response] = []

                    def handler(request: httpx.Request) -> httpx.Response:
                        if len(responses) == 0:
                            response = httpx.Response(
                                status_code,
                                json={
                                    "error": {
                                        "message": f"unsupported parameter: {field}",
                                        "type": "invalid_request_error",
                                        "code": "unsupported_parameter",
                                        "param": field,
                                    }
                                },
                                request=request,
                            )
                        else:
                            response = httpx.Response(
                                200,
                                headers={"content-type": "text/event-stream"},
                                content=successful_chat_sse(),
                                request=request,
                            )
                        responses.append(response)
                        return response

                    pool = RecordingPool(handler)
                    response = await self.post(self.config(), pool)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(len(pool.requests), 2)
                    self.assertTrue(responses[0].is_closed)
                    first_body = json.loads(pool.requests[0].content)
                    second_body = json.loads(pool.requests[1].content)
                    self.assertIn(field, first_body)
                    self.assertNotIn(field, second_body)
                    self.assertEqual(
                        second_body,
                        {key: value for key, value in first_body.items() if key != field},
                    )
                    await pool.aclose()

    async def test_second_rejection_is_returned_without_third_request(self) -> None:
        responses: list[httpx.Response] = []

        def handler(request: httpx.Request) -> httpx.Response:
            response = httpx.Response(
                400,
                json={"error": {"message": "unsupported", "param": "verbosity"}},
                request=request,
            )
            responses.append(response)
            return response

        pool = RecordingPool(handler)
        response = await self.post(self.config(), pool)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(pool.requests), 2)
        self.assertTrue(all(item.is_closed for item in responses))
        await pool.aclose()

    async def test_anchored_message_can_retry_but_arbitrary_substring_cannot(self) -> None:
        cases = [
            ("Unsupported parameter: 'verbosity'.", 2),
            ("Prompt mentioned unsupported parameter verbosity in prose", 1),
        ]
        for message, expected_requests in cases:
            with self.subTest(message=message):
                calls = 0

                def handler(request: httpx.Request) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return httpx.Response(
                            400,
                            json={"error": {"message": message}},
                            request=request,
                        )
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=successful_chat_sse(),
                        request=request,
                    )

                pool = RecordingPool(handler)
                response = await self.post(self.config(), pool)
                self.assertEqual(len(pool.requests), expected_requests)
                self.assertEqual(response.status_code, 200 if expected_requests == 2 else 400)
                await pool.aclose()

    async def test_retry_switch_disables_compatibility_retry(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(
                400,
                json={"error": {"message": "unsupported", "param": "verbosity"}},
                request=request,
            )
        )
        response = await self.post(self.config(retry=False), pool)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(len(pool.requests), 1)
        await pool.aclose()


class RouteNormalizationTests(unittest.IsolatedAsyncioTestCase):
    async def request(
        self,
        cfg: ProxyConfig,
        pool: RecordingPool,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> httpx.Response:
        app = build_app(cfg, pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            return await client.request(method, path, **kwargs)

    async def test_anthropic_paths_have_exactly_one_v1_segment(self) -> None:
        cases = [
            ("https://anthropic.test/v1", "/v1/messages", "/v1/messages"),
            ("https://anthropic.test", "/v1/messages", "/v1/messages"),
            ("https://anthropic.test/v1", "/anthropic/messages", "/v1/messages"),
        ]
        for base_url, request_path, expected_path in cases:
            with self.subTest(base_url=base_url, request_path=request_path):
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        json={"content": "ok"},
                        request=request,
                    )
                )
                cfg = test_config(upstreams={"anthropic": {"base_url": base_url}})
                response = await self.request(
                    cfg,
                    pool,
                    "POST",
                    request_path,
                    json={"model": "claude-test", "messages": []},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(pool.requests[0].url.path, expected_path)
                self.assertEqual(response.json()["type"], "message")
                await pool.aclose()

    async def test_direct_chat_paths_route_to_one_openai_chat_endpoint(self) -> None:
        for path in (
            "/v1/chat/completions",
            "/openai/chat/completions",
            "/openai/v1/chat/completions",
        ):
            with self.subTest(path=path):
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl_direct",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }],
                        },
                        request=request,
                    )
                )
                cfg = test_config(
                    upstreams={"openai": {"base_url": "https://openai.test/v1"}},
                    model_map={"openai": {"gpt-5.5": "mapped-coder"}},
                )
                response = await self.request(
                    cfg,
                    pool,
                    "POST",
                    path,
                    json={"model": "gpt-5.5", "messages": []},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(pool.requests[0].url.host, "openai.test")
                self.assertEqual(pool.requests[0].url.path, "/v1/chat/completions")
                self.assertEqual(json.loads(pool.requests[0].content)["model"], "mapped-coder")
                await pool.aclose()

    async def test_direct_chat_stream_is_raw_backpressured_and_closed_once(self) -> None:
        raw_sse = b'data: {"choices":[{"delta":{"content":"raw"}}]}\n\ndata: [DONE]\n\n'
        first_end = raw_sse.index(b"\n\n") + 2
        for path in (
            "/v1/chat/completions",
            "/openai/chat/completions",
            "/openai/v1/chat/completions",
        ):
            with self.subTest(path=path):
                stream = GatedAsyncByteStream(
                    [raw_sse[:first_end], raw_sse[first_end:]],
                    gate_after_first=True,
                )
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        headers={
                            "content-type": "text/event-stream",
                            "x-upstream-request-id": "req-direct",
                            "connection": "x-private",
                            "x-private": "blocked",
                        },
                        stream=stream,
                        request=request,
                    )
                )
                cfg = test_config(
                    upstreams={"openai": {"base_url": "https://openai.test/v1"}},
                    model_map={"openai": {"gpt-5.5": "mapped-coder"}},
                )
                app = build_app(cfg, pool=pool)
                exchange = DirectASGIExchange(
                    path,
                    {"model": "gpt-5.5", "messages": [], "stream": True},
                )
                task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))

                await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
                await asyncio.wait_for(stream.blocked.wait(), timeout=2)
                self.assertFalse(stream.gate.is_set())
                self.assertEqual(stream.close_calls, 0)
                stream.gate.set()
                await asyncio.wait_for(task, timeout=2)

                self.assertEqual(exchange.response_body, raw_sse)
                self.assertTrue(
                    exchange.response_headers[b"content-type"].startswith(b"text/event-stream")
                )
                self.assertEqual(
                    exchange.response_headers[b"x-upstream-request-id"],
                    b"req-direct",
                )
                self.assertNotIn(b"x-private", exchange.response_headers)
                self.assertEqual(json.loads(pool.requests[0].content)["model"], "mapped-coder")
                self.assertEqual(stream.close_calls, 1)
                await pool.aclose()

    async def test_direct_chat_cancellation_closes_each_route_once(self) -> None:
        first = b'data: {"choices":[]}\n\n'
        for path in (
            "/v1/chat/completions",
            "/openai/chat/completions",
            "/openai/v1/chat/completions",
        ):
            with self.subTest(path=path):
                stream = GatedAsyncByteStream([first, b"data: [DONE]\n\n"], gate_after_first=True)
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        stream=stream,
                        request=request,
                    )
                )
                app = build_app(test_config(), pool=pool)
                exchange = DirectASGIExchange(
                    path,
                    {"model": "gpt-5.5", "messages": [], "stream": True},
                )
                task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))
                await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
                await asyncio.wait_for(stream.blocked.wait(), timeout=2)
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                self.assertEqual(stream.close_calls, 1)
                await pool.aclose()

    async def test_codex_markers_select_openai_models_and_exact_discovery_envelope(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "unvalidated-model"}]},
                request=request,
            )

        cfg = test_config(
            upstreams={
                "openai": {"base_url": "https://openai.test/v1"},
                "anthropic": {"base_url": "https://anthropic.test/v1"},
            }
        )
        cases = [
            ("/v1/models", {}, "anthropic.test", False),
            ("/v1/models?client_version=0.144.6", {}, "openai.test", True),
            ("/v1/models", {"originator": "codex_exec"}, "openai.test", True),
            ("/v1/models", {"user-agent": "codex-cli/0.144.6"}, "openai.test", True),
            ("/openai/v1/models", {}, "openai.test", False),
            ("/openai/v1/models", {"originator": "codex_exec"}, "openai.test", True),
        ]
        for path, headers, expected_host, codex_envelope in cases:
            with self.subTest(path=path, headers=headers):
                pool = RecordingPool(handler)
                response = await self.request(cfg, pool, "GET", path, headers=headers)
                self.assertEqual(pool.requests[0].url.host, expected_host)
                if codex_envelope:
                    self.assertEqual(
                        response.content,
                        (FIXTURES / "codex_models_response.json").read_text().strip().encode(),
                    )
                else:
                    self.assertEqual(response.json()["object"], "list")
                await pool.aclose()

    async def test_native_models_envelope_is_preserved_for_codex(self) -> None:
        native = {"models": [{"slug": "configured-model"}], "next": None}
        pool = RecordingPool(
            lambda request: httpx.Response(200, json=native, request=request)
        )
        response = await self.request(
            test_config(),
            pool,
            "GET",
            "/openai/v1/models",
            headers={"originator": "codex_exec"},
        )
        self.assertEqual(response.json(), native)
        await pool.aclose()

    async def test_runtime_compat_flags_control_shape_injection(self) -> None:
        openai_pool = RecordingPool(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {"content": "ok"},
                        "finish_reason": "stop",
                    }]
                },
                request=request,
            )
        )
        openai_cfg = test_config(
            compat={
                "openai": {
                    "inject_empty_usage": False,
                    "inject_empty_system_fingerprint": False,
                }
            }
        )
        openai_response = await self.request(
            openai_cfg,
            openai_pool,
            "POST",
            "/v1/chat/completions",
            json={"model": "gpt-5.5", "messages": []},
        )
        self.assertNotIn("usage", openai_response.json())
        self.assertNotIn("system_fingerprint", openai_response.json())
        await openai_pool.aclose()

        anthropic_pool = RecordingPool(
            lambda request: httpx.Response(200, json={"model": "claude-test"}, request=request)
        )
        anthropic_cfg = test_config(
            compat={
                "anthropic": {
                    "inject_empty_usage": False,
                    "inject_missing_content_as_text": False,
                }
            }
        )
        anthropic_response = await self.request(
            anthropic_cfg,
            anthropic_pool,
            "POST",
            "/anthropic/messages",
            json={"model": "claude-test", "messages": []},
        )
        self.assertNotIn("usage", anthropic_response.json())
        self.assertNotIn("content", anthropic_response.json())
        await anthropic_pool.aclose()


class AnthropicRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def request(
        self,
        cfg: ProxyConfig,
        pool: RecordingPool,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> httpx.Response:
        app = build_app(cfg, pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            return await client.request(method, path, **kwargs)

    def config(self, **overrides: Any) -> ProxyConfig:
        return test_config(
            upstreams={"anthropic": {"base_url": "https://anthropic.test/v1"}},
            model_map={"anthropic": {"claude-client": "claude-upstream"}},
            **overrides,
        )

    async def test_messages_entries_map_request_and_normalize_response(self) -> None:
        for path in ("/v1/messages", "/anthropic/messages"):
            with self.subTest(path=path):
                pool = RecordingPool(
                    lambda request: httpx.Response(
                        200,
                        json={"content": "hello"},
                        request=request,
                    )
                )
                response = await self.request(
                    self.config(),
                    pool,
                    "POST",
                    path,
                    json={
                        "model": "claude-client",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                upstream_body = json.loads(pool.requests[0].content)
                self.assertEqual(pool.requests[0].url.path, "/v1/messages")
                self.assertEqual(upstream_body["model"], "claude-upstream")
                payload = response.json()
                self.assertEqual(payload["type"], "message")
                self.assertEqual(payload["role"], "assistant")
                self.assertEqual(payload["content"], [{"type": "text", "text": "hello"}])
                await pool.aclose()

    async def test_batch_nested_models_are_mapped(self) -> None:
        pool = RecordingPool(
            lambda request: httpx.Response(200, json={"id": "batch_1"}, request=request)
        )
        response = await self.request(
            self.config(),
            pool,
            "POST",
            "/v1/messages/batches",
            json={
                "requests": [{
                    "custom_id": "one",
                    "params": {"model": "claude-client", "messages": []},
                }]
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(pool.requests[0].url.path, "/v1/messages/batches")
        self.assertEqual(
            json.loads(pool.requests[0].content)["requests"][0]["params"]["model"],
            "claude-upstream",
        )
        await pool.aclose()

    async def test_batch_results_and_message_sse_remain_raw_and_close_once(self) -> None:
        cases = [
            (
                "/anthropic/messages/batches/batch_1/results",
                "GET",
                None,
                b'{"custom_id":"one","result":{"type":"succeeded"}}\n',
                "application/x-ndjson",
            ),
            (
                "/v1/messages",
                "POST",
                {"model": "claude-client", "messages": [], "stream": True},
                b"event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                "text/event-stream",
            ),
        ]
        for path, method, body, raw, media_type in cases:
            with self.subTest(path=path):
                first_end = max(1, len(raw) // 2)
                stream = GatedAsyncByteStream(
                    [raw[:first_end], raw[first_end:]],
                    gate_after_first=True,
                )
                pool = RecordingPool(
                    lambda request, mt=media_type: httpx.Response(
                        200,
                        headers={
                            "content-type": mt,
                            "x-upstream-request-id": "anthropic-req",
                        },
                        stream=stream,
                        request=request,
                    )
                )
                app = build_app(self.config(), pool=pool)
                exchange = DirectASGIExchange(path, body, method=method)
                task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))
                await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
                await asyncio.wait_for(stream.blocked.wait(), timeout=2)
                self.assertEqual(stream.close_calls, 0)
                stream.gate.set()
                await asyncio.wait_for(task, timeout=2)
                self.assertEqual(exchange.response_body, raw)
                self.assertTrue(
                    exchange.response_headers[b"content-type"].startswith(media_type.encode())
                )
                self.assertEqual(
                    exchange.response_headers[b"x-upstream-request-id"],
                    b"anthropic-req",
                )
                self.assertEqual(stream.close_calls, 1)
                await pool.aclose()

    async def test_anthropic_stream_cancellation_closes_upstream(self) -> None:
        stream = GatedAsyncByteStream(
            [b"event: ping\ndata: {}\n\n", b"event: message_stop\ndata: {}\n\n"],
            gate_after_first=True,
        )
        pool = RecordingPool(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream,
                request=request,
            )
        )
        app = build_app(self.config(), pool=pool)
        exchange = DirectASGIExchange(
            "/v1/messages",
            {"model": "claude-client", "messages": [], "stream": True},
        )
        task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))
        await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
        await asyncio.wait_for(stream.blocked.wait(), timeout=2)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self.assertEqual(stream.close_calls, 1)
        await pool.aclose()

    async def test_count_tokens_fallback_is_limited_to_unsupported_or_connect_failures(self) -> None:
        for status_code in (404, 405, 501):
            with self.subTest(status_code=status_code):
                pool = RecordingPool(
                    lambda request, status=status_code: httpx.Response(
                        status,
                        json={"error": {"message": "unsupported"}},
                        request=request,
                    )
                )
                response = await self.request(
                    self.config(),
                    pool,
                    "POST",
                    "/v1/messages/count_tokens",
                    json={"model": "claude-client", "messages": []},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("input_tokens", response.json())
                await pool.aclose()

        for exception_type in (httpx.ConnectError, httpx.ConnectTimeout):
            with self.subTest(exception_type=exception_type):
                pool = RecordingPool(
                    lambda request, exc=exception_type: (_ for _ in ()).throw(
                        exc("cannot connect", request=request)
                    )
                )
                response = await self.request(
                    self.config(),
                    pool,
                    "POST",
                    "/v1/messages/count_tokens",
                    json={"model": "claude-client", "messages": []},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("input_tokens", response.json())
                await pool.aclose()

    async def test_count_tokens_preserves_auth_rate_server_and_read_timeout_errors(self) -> None:
        for status_code in (401, 403, 429, 500, 503):
            with self.subTest(status_code=status_code):
                upstream_error = {"error": {"message": f"status {status_code}"}}
                pool = RecordingPool(
                    lambda request, status=status_code: httpx.Response(
                        status,
                        json=upstream_error,
                        request=request,
                    )
                )
                response = await self.request(
                    self.config(),
                    pool,
                    "POST",
                    "/v1/messages/count_tokens",
                    json={"model": "claude-client", "messages": []},
                )
                self.assertEqual(response.status_code, status_code)
                self.assertEqual(response.json(), upstream_error)
                await pool.aclose()

        pool = RecordingPool(
            lambda request: (_ for _ in ()).throw(
                httpx.ReadTimeout("read timed out", request=request)
            )
        )
        response = await self.request(
            self.config(),
            pool,
            "POST",
            "/v1/messages/count_tokens",
            json={"model": "claude-client", "messages": []},
        )
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("input_tokens", response.json())
        await pool.aclose()

    async def test_disabled_count_tokens_fallback_preserves_unsupported_and_connect_errors(self) -> None:
        cfg = self.config(compat={"anthropic": {"count_tokens_fallback": False}})
        status_pool = RecordingPool(
            lambda request: httpx.Response(
                404,
                json={"error": {"message": "missing"}},
                request=request,
            )
        )
        response = await self.request(
            cfg,
            status_pool,
            "POST",
            "/v1/messages/count_tokens",
            json={"model": "claude-client", "messages": []},
        )
        self.assertEqual(response.status_code, 404)
        await status_pool.aclose()

        connect_pool = RecordingPool(
            lambda request: (_ for _ in ()).throw(
                httpx.ConnectError("cannot connect", request=request)
            )
        )
        response = await self.request(
            cfg,
            connect_pool,
            "POST",
            "/v1/messages/count_tokens",
            json={"model": "claude-client", "messages": []},
        )
        self.assertEqual(response.status_code, 502)
        await connect_pool.aclose()


class OperationalHardeningTests(unittest.IsolatedAsyncioTestCase):
    def sensitive_config(self) -> ProxyConfig:
        data = deep_merge(
            deepcopy(DEFAULT_CONFIG),
            {
                "allow_insecure_upstream_tls": False,
                "upstreams": {
                    "openai": {
                        "base_url": "https://url-user:url-password@openai.test/v1?query-canary=yes",
                        "api_key": "upstream-key-canary",
                    },
                    "anthropic": {
                        "base_url": "https://anthropic.test/v1#fragment-canary",
                        "api_key": "anthropic-key-canary",
                    },
                },
                "outbound_proxy": {
                    "enabled": True,
                    "url": "http://proxy-user:proxy-pass@proxy.test:8080?proxy-query-canary=yes",
                },
                "local_auth": {
                    "enabled": False,
                    "api_keys": ["local-key-canary"],
                },
            },
        )
        return ProxyConfig(data=data)

    async def test_health_exposes_only_safe_runtime_booleans_and_numbers(self) -> None:
        cfg = self.sensitive_config()
        pool = RecordingPool(lambda request: httpx.Response(200, request=request))
        app = build_app(cfg, pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            response = await client.get("/healthz")

        payload = response.json()
        rendered = response.text
        self.assertEqual(payload["adapter_enabled"], True)
        self.assertEqual(payload["verify_upstream_tls"], True)
        self.assertEqual(payload["outbound_proxy"], {
            "enabled": True,
            "openai_enabled": True,
            "anthropic_enabled": True,
            "trust_env": False,
        })
        self.assertEqual(payload["limits"]["max_request_body_bytes"], 32 * 1024 * 1024)
        self.assertEqual(payload["limits"]["max_connections"], 100)
        self.assertEqual(payload["limits"]["read_timeout_seconds"], 600)
        for canary in (
            "url-user",
            "url-password",
            "query-canary",
            "fragment-canary",
            "proxy-user",
            "proxy-pass",
            "proxy-query-canary",
            "upstream-key-canary",
            "anthropic-key-canary",
            "local-key-canary",
            "openai.test",
            "anthropic.test",
            "proxy.test",
        ):
            self.assertNotIn(canary, rendered)
        await pool.aclose()

    async def test_request_logs_are_structured_and_never_contain_payload_or_secrets(self) -> None:
        canaries = (
            "prompt-canary-1",
            "image-url-canary-2",
            "tool-output-canary-3",
            "upstream-key-canary",
            "local-key-canary",
            "url-password",
            "query-canary",
        )
        pool = RecordingPool(
            lambda request: httpx.Response(
                400,
                json={
                    "error": {
                        "message": "request rejected: " + " ".join(canaries),
                        "type": "invalid_request_error",
                    }
                },
                request=request,
            )
        )
        app = build_app(self.sensitive_config(), pool=pool)
        with self.assertLogs("local_proxy", level="INFO") as captured:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy.test",
            ) as client:
                response = await client.post(
                    "/v1/responses",
                    json={
                        "model": "gpt-5.5",
                        "input": "prompt-canary-1 image-url-canary-2 tool-output-canary-3",
                    },
                    headers={"x-request-id": "safe-request-123"},
                )

        log_text = "\n".join(captured.output)
        combined = log_text + response.text
        self.assertIn("request_id=safe-request-123", log_text)
        self.assertIn("method=POST", log_text)
        self.assertIn("route=/v1/responses", log_text)
        self.assertIn("protocol=openai", log_text)
        self.assertIn("status=400", log_text)
        self.assertRegex(log_text, r"elapsed_ms=\d+(?:\.\d+)?")
        for canary in canaries:
            self.assertNotIn(canary, combined)
        await pool.aclose()

    async def test_unsafe_request_id_is_replaced_and_exception_category_is_logged(self) -> None:
        pool = RecordingPool(
            lambda request: (_ for _ in ()).throw(
                httpx.ConnectError("connect failed", request=request)
            )
        )
        app = build_app(test_config(), pool=pool)
        with self.assertLogs("local_proxy", level="INFO") as captured:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://proxy.test",
            ) as client:
                response = await client.post(
                    "/v1/responses",
                    json={"model": "gpt-5.5", "input": "hi"},
                    headers={"x-request-id": "unsafe id with spaces"},
                )

        request_id = response.headers["x-request-id"]
        self.assertNotEqual(request_id, "unsafe id with spaces")
        self.assertRegex(request_id, r"^req_[0-9a-f]+$")
        log_text = "\n".join(captured.output)
        self.assertIn(f"request_id={request_id}", log_text)
        self.assertIn("exception=ConnectError", log_text)
        self.assertNotIn("unsafe id with spaces", log_text)
        await pool.aclose()

    async def test_stream_logs_actual_completion_and_cancellation(self) -> None:
        raw = b'data: {"choices":[]}\n\ndata: [DONE]\n\n'
        normal_stream = GatedAsyncByteStream([raw])
        normal_pool = RecordingPool(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=normal_stream,
                request=request,
            )
        )
        normal_app = build_app(test_config(), pool=normal_pool)
        normal_exchange = DirectASGIExchange(
            "/v1/chat/completions",
            {"model": "gpt-5.5", "messages": [], "stream": True},
        )
        with self.assertLogs("local_proxy", level="INFO") as completed_logs:
            await normal_app(
                normal_exchange.scope,
                normal_exchange.receive,
                normal_exchange.send,
            )
        self.assertIn("outcome=completed", "\n".join(completed_logs.output))
        await normal_pool.aclose()

        cancel_stream = GatedAsyncByteStream(
            [raw[: raw.index(b"\n\n") + 2], raw[raw.index(b"\n\n") + 2 :]],
            gate_after_first=True,
        )
        cancel_pool = RecordingPool(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=cancel_stream,
                request=request,
            )
        )
        cancel_app = build_app(test_config(), pool=cancel_pool)
        cancel_exchange = DirectASGIExchange(
            "/v1/chat/completions",
            {"model": "gpt-5.5", "messages": [], "stream": True},
        )
        with self.assertLogs("local_proxy", level="INFO") as cancelled_logs:
            task = asyncio.create_task(
                cancel_app(
                    cancel_exchange.scope,
                    cancel_exchange.receive,
                    cancel_exchange.send,
                )
            )
            await asyncio.wait_for(cancel_exchange.first_body.wait(), timeout=2)
            await asyncio.wait_for(cancel_stream.blocked.wait(), timeout=2)
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self.assertIn("outcome=cancelled", "\n".join(cancelled_logs.output))
        await cancel_pool.aclose()

    async def test_tls_disabled_lifespan_emits_one_safe_warning(self) -> None:
        data = deepcopy(DEFAULT_CONFIG)
        data["allow_insecure_upstream_tls"] = True
        data["local_auth"]["enabled"] = False
        cfg = ProxyConfig(data=data)
        pool = RecordingPool(lambda request: httpx.Response(200, request=request))
        app = build_app(cfg, pool=pool)
        with self.assertLogs("local_proxy", level="WARNING") as captured:
            async with app.router.lifespan_context(app):
                pass
        warnings = [line for line in captured.output if "tls_verification_disabled" in line]
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("http", warnings[0].lower())


class ResourceBehaviorTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_adapter_requests_reuse_pool_and_cancel_stream_cleanly(self) -> None:
        created_clients: list[httpx.AsyncClient] = []
        gated_streams: list[GatedAsyncByteStream] = []

        def upstream_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if body.get("stream"):
                chat_wire = (FIXTURES / "chat_text_stream.sse").read_bytes()
                first_end = chat_wire.index(b"\n\n") + 2
                stream = GatedAsyncByteStream(
                    [chat_wire[:first_end], chat_wire[first_end:]],
                    gate_after_first=True,
                )
                gated_streams.append(stream)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=stream,
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_resource",
                    "created": 1787144000,
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }],
                },
                request=request,
            )

        def client_factory(**kwargs: Any) -> httpx.AsyncClient:
            client = httpx.AsyncClient(
                transport=httpx.MockTransport(upstream_handler),
                **kwargs,
            )
            created_clients.append(client)
            return client

        cfg = test_config()
        pool = ClientPool(cfg, client_factory=client_factory)
        app = build_app(cfg, pool=pool)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.test",
        ) as client:
            responses = await asyncio.gather(*[
                client.post(
                    "/v1/responses",
                    json={"model": "gpt-5.5", "input": f"request {index}", "stream": False},
                )
                for index in range(50)
            ])

        self.assertTrue(all(response.status_code == 200 for response in responses))
        self.assertTrue(
            all(response.json()["output"][0]["content"][0]["text"] == "ok" for response in responses)
        )
        self.assertEqual(len(created_clients), 1)

        exchange = DirectASGIExchange(
            "/v1/responses",
            {"model": "gpt-5.5", "input": "cancel", "stream": True},
        )
        task = asyncio.create_task(app(exchange.scope, exchange.receive, exchange.send))
        await asyncio.wait_for(exchange.first_body.wait(), timeout=2)
        await asyncio.wait_for(gated_streams[0].blocked.wait(), timeout=2)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self.assertEqual(gated_streams[0].close_calls, 1)

        await pool.aclose()
        self.assertTrue(all(client.is_closed for client in created_clients))
