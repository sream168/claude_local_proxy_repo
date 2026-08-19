from __future__ import annotations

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
