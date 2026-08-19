from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from proxy import ProxyConfig, build_app  # noqa: E402

EXPECTED_CODEX_VERSION = "0.144.6"
LOCAL_KEY_CANARY = "acceptance-local-key-canary"
UPSTREAM_KEY_CANARY = "acceptance-upstream-key-canary"
MAPPED_MODEL = "acceptance-chat-model"


def check_codex_version() -> None:
    result = subprocess.run(
        ["codex", "--version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    rendered = f"{result.stdout}\n{result.stderr}"
    matched = re.search(r"codex-cli\s+(\d+\.\d+\.\d+)", rendered)
    if result.returncode != 0 or matched is None:
        raise RuntimeError(f"cannot execute codex --version: {rendered.strip()}")
    if matched.group(1) != EXPECTED_CODEX_VERSION:
        raise RuntimeError(
            f"Codex CLI {EXPECTED_CODEX_VERSION} is required; found {matched.group(1)}"
        )


def bound_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    return sock, int(sock.getsockname()[1])


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def text_chat_stream(text: str) -> bytes:
    payloads: list[Any] = [
        {
            "id": "chatcmpl_acceptance_text",
            "object": "chat.completion.chunk",
            "created": 1787144000,
            "model": MAPPED_MODEL,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": None,
            }],
        },
        {
            "id": "chatcmpl_acceptance_text",
            "object": "chat.completion.chunk",
            "created": 1787144000,
            "model": MAPPED_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl_acceptance_text",
            "object": "chat.completion.chunk",
            "created": 1787144000,
            "model": MAPPED_MODEL,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
    ]
    return b"".join(
        [f"data: {compact_json(payload)}\n\n".encode() for payload in payloads]
        + [b"data: [DONE]\n\n"]
    )


def tool_chat_stream(name: str, arguments: str, call_id: str) -> bytes:
    payloads = [
        {
            "id": "chatcmpl_acceptance_tool",
            "object": "chat.completion.chunk",
            "created": 1787144001,
            "model": MAPPED_MODEL,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }],
                },
                "finish_reason": None,
            }],
        },
        {
            "id": "chatcmpl_acceptance_tool",
            "object": "chat.completion.chunk",
            "created": 1787144001,
            "model": MAPPED_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]
    return b"".join(
        [f"data: {compact_json(payload)}\n\n".encode() for payload in payloads]
        + [b"data: [DONE]\n\n"]
    )


class FakeChatUpstream:
    def __init__(self, scenario: str, workdir: Path, capture_file: Path) -> None:
        self.scenario = scenario
        self.workdir = workdir
        self.capture_file = capture_file
        self.records: list[dict[str, Any]] = []
        self.chat_bodies: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.responses_posts = 0
        self.call_id = "call_acceptance_pwd"
        self.app = FastAPI(lifespan=None)
        self._register_routes()

    def capture(self, request: Request, *, body: Any = None) -> None:
        record = {
            "method": request.method,
            "path": request.url.path,
            "query": dict(request.query_params),
            "user_agent": request.headers.get("user-agent"),
            "originator": request.headers.get("originator"),
            "request_id": request.headers.get("x-request-id"),
            "body": body,
        }
        self.records.append(record)
        self.capture_file.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def fail(self, message: str) -> JSONResponse:
        self.errors.append(message)
        return JSONResponse(
            {"error": {"message": message, "type": "acceptance_error"}},
            status_code=500,
        )

    @staticmethod
    async def stream_bytes(wire: bytes):
        midpoint = max(1, len(wire) // 2)
        yield wire[:midpoint]
        await asyncio.sleep(0)
        yield wire[midpoint:]

    def _register_routes(self) -> None:
        @self.app.get("/healthz")
        async def healthz() -> dict[str, bool]:
            return {"ok": True}

        @self.app.get("/v1/models")
        async def models(request: Request) -> dict[str, Any]:
            self.capture(request)
            return {
                "object": "list",
                "data": [{"id": MAPPED_MODEL, "object": "model"}],
            }

        @self.app.post("/v1/responses")
        async def reject_responses(request: Request) -> JSONResponse:
            self.responses_posts += 1
            self.capture(request, body=await request.json())
            return self.fail("fake upstream must never receive /v1/responses")

        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            body = await request.json()
            self.capture(request, body=body)
            self.chat_bodies.append(body)
            if body.get("model") != MAPPED_MODEL:
                return self.fail(f"unexpected mapped model: {body.get('model')!r}")
            if body.get("reasoning_effort") != "xhigh":
                return self.fail(f"unexpected reasoning effort: {body.get('reasoning_effort')!r}")
            if body.get("stream") is not True:
                return self.fail("Codex Chat request must stream")
            if not isinstance(body.get("messages"), list) or not body["messages"]:
                return self.fail("Codex Chat request has no messages")

            if self.scenario == "text":
                if len(self.chat_bodies) != 1:
                    return self.fail("text scenario issued more than one Chat request")
                return StreamingResponse(
                    self.stream_bytes(text_chat_stream("hello")),
                    media_type="text/event-stream",
                )

            if len(self.chat_bodies) == 1:
                tools = body.get("tools")
                if not isinstance(tools, list):
                    return self.fail("tool scenario did not advertise Chat tools")
                names = {
                    tool.get("function", {}).get("name"): tool
                    for tool in tools
                    if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                }
                if "exec_command" in names:
                    selected_name = "exec_command"
                    arguments = compact_json({"cmd": "pwd"})
                elif "exec" in names:
                    selected_name = "exec"
                    code = (
                        'const result = await exec_command({"cmd":"pwd"}); '
                        "console.log(result.output ?? result);"
                    )
                    arguments = compact_json({"input": code})
                else:
                    return self.fail(
                        "Codex advertised neither exec_command nor the custom exec wrapper; "
                        f"tools={sorted(name for name in names if isinstance(name, str))}"
                    )
                return StreamingResponse(
                    self.stream_bytes(
                        tool_chat_stream(selected_name, arguments, self.call_id)
                    ),
                    media_type="text/event-stream",
                )

            if len(self.chat_bodies) == 2:
                messages = body["messages"]
                assistant_position = next(
                    (
                        index
                        for index, message in enumerate(messages)
                        if isinstance(message, dict)
                        and message.get("role") == "assistant"
                        and message.get("tool_calls")
                    ),
                    None,
                )
                if assistant_position is None or assistant_position + 1 >= len(messages):
                    return self.fail("second Chat request did not replay assistant/tool history")
                assistant = messages[assistant_position]
                tool_message = messages[assistant_position + 1]
                tool_calls = assistant.get("tool_calls") or []
                if tool_calls[0].get("id") != self.call_id:
                    return self.fail("assistant tool call ID changed during round trip")
                if tool_message.get("role") != "tool":
                    return self.fail("assistant tool call is not followed by a tool result")
                if tool_message.get("tool_call_id") != self.call_id:
                    return self.fail("tool result call ID does not match assistant call ID")
                if str(self.workdir) not in compact_json(tool_message.get("content")):
                    return self.fail("pwd tool result does not name the temporary work directory")
                return StreamingResponse(
                    self.stream_bytes(text_chat_stream("tool complete")),
                    media_type="text/event-stream",
                )

            return self.fail("tool scenario issued more than two Chat requests")


async def wait_ready(url: str, tasks: list[asyncio.Task[Any]]) -> None:
    deadline = asyncio.get_running_loop().time() + 10
    async with httpx.AsyncClient(timeout=0.5) as client:
        while asyncio.get_running_loop().time() < deadline:
            for task in tasks:
                if task.done():
                    exception = task.exception()
                    raise RuntimeError(f"server exited before readiness: {exception!r}")
            try:
                response = await client.get(url)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
    raise TimeoutError(f"server did not become ready within 10 seconds: {url}")


async def stop_process(process: asyncio.subprocess.Process | None) -> None:
    if process is None or process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=3)
    except TimeoutError:
        process.kill()
        await process.wait()


async def run_codex(
    codex_home: Path,
    workdir: Path,
    output_file: Path,
    prompt: str,
) -> tuple[int, str, str]:
    environment = os.environ.copy()
    environment["CODEX_HOME"] = str(codex_home)
    environment["OPENAI_API_KEY"] = LOCAL_KEY_CANARY
    command = [
        "codex",
        "exec",
        "--strict-config",
        "--ignore-rules",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--output-last-message",
        str(output_file),
        "--cd",
        str(workdir),
        prompt,
    ]
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=environment,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(),
            timeout=30,
        )
        return (
            int(process.returncode or 0),
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
        )
    except TimeoutError as exc:
        raise TimeoutError("codex exec exceeded the 30-second acceptance deadline") from exc
    finally:
        await stop_process(process)


async def run_scenario(scenario: str) -> None:
    check_codex_version()
    with tempfile.TemporaryDirectory(prefix=f"codex-proxy-{scenario}-") as temp_dir:
        temp = Path(temp_dir)
        workdir = temp / "workdir"
        codex_home = temp / "codex-home"
        workdir.mkdir()
        codex_home.mkdir()
        subprocess.run(
            ["git", "init", "-q", str(workdir)],
            check=True,
            capture_output=True,
            text=True,
        )

        fake_socket, fake_port = bound_socket()
        proxy_socket, proxy_port = bound_socket()
        output_file = temp / "last-message.txt"
        capture_file = temp / "fake-upstream-requests.json"
        proxy_config_file = temp / "proxy-config.yaml"
        fake = FakeChatUpstream(scenario, workdir, capture_file)

        proxy_data = {
            "listen_host": "127.0.0.1",
            "listen_port": proxy_port,
            "allow_insecure_upstream_tls": False,
            "upstreams": {
                "openai": {
                    "base_url": f"http://127.0.0.1:{fake_port}/v1",
                    "api_key": UPSTREAM_KEY_CANARY,
                },
                "anthropic": {
                    "base_url": f"http://127.0.0.1:{fake_port}/v1",
                    "api_key": UPSTREAM_KEY_CANARY,
                },
            },
            "local_auth": {
                "enabled": True,
                "api_keys": [LOCAL_KEY_CANARY],
                "accept_bearer": True,
                "accept_x_api_key": True,
            },
            "model_map": {
                "openai": {"gpt-5.5": MAPPED_MODEL, "gpt-5.4": MAPPED_MODEL},
                "anthropic": {},
            },
            "compat": {
                "openai": {
                    "responses_to_chat": {
                        "enabled": True,
                        "reasoning_effort_map": {"xhigh": "xhigh", "high": "high"},
                    }
                }
            },
        }
        proxy_config_file.write_text(
            yaml.safe_dump(proxy_data, sort_keys=False),
            encoding="utf-8",
        )
        proxy_cfg = ProxyConfig.load(proxy_config_file)
        proxy_app = build_app(proxy_cfg)

        (codex_home / "config.toml").write_text(
            "\n".join(
                [
                    'model = "gpt-5.5"',
                    'model_provider = "local-chat-proxy"',
                    'model_reasoning_effort = "xhigh"',
                    'approval_policy = "never"',
                    'sandbox_mode = "read-only"',
                    "",
                    "[model_providers.local-chat-proxy]",
                    'name = "Local Acceptance Proxy"',
                    f'base_url = "http://127.0.0.1:{proxy_port}/openai/v1"',
                    'env_key = "OPENAI_API_KEY"',
                    'wire_api = "responses"',
                    "",
                ]
            ),
            encoding="utf-8",
        )

        fake_server = uvicorn.Server(
            uvicorn.Config(fake.app, host="127.0.0.1", port=fake_port, log_level="error")
        )
        proxy_server = uvicorn.Server(
            uvicorn.Config(proxy_app, host="127.0.0.1", port=proxy_port, log_level="error")
        )
        fake_task = asyncio.create_task(fake_server.serve(sockets=[fake_socket]))
        proxy_task = asyncio.create_task(proxy_server.serve(sockets=[proxy_socket]))
        server_tasks = [fake_task, proxy_task]

        try:
            await wait_ready(f"http://127.0.0.1:{fake_port}/healthz", server_tasks)
            await wait_ready(f"http://127.0.0.1:{proxy_port}/healthz", server_tasks)

            async with httpx.AsyncClient(timeout=5) as client:
                preflight = await client.get(
                    f"http://127.0.0.1:{proxy_port}/openai/v1/models",
                    params={"client_version": EXPECTED_CODEX_VERSION},
                    headers={
                        "authorization": f"Bearer {LOCAL_KEY_CANARY}",
                        "originator": "codex_exec",
                        "x-request-id": "acceptance-preflight",
                    },
                )
            expected_models = (
                REPO_ROOT / "tests" / "fixtures" / "codex_models_response.json"
            ).read_text(encoding="utf-8").strip().encode()
            if preflight.status_code != 200 or preflight.content != expected_models:
                raise AssertionError(
                    f"Codex models preflight mismatch: {preflight.status_code} {preflight.text}"
                )

            prompt = (
                "Reply with exactly: hello"
                if scenario == "text"
                else "Use the safe command tool to run pwd, then reply with exactly: tool complete"
            )
            return_code, stdout, stderr = await run_codex(
                codex_home,
                workdir,
                output_file,
                prompt,
            )
            if return_code != 0:
                raise AssertionError(
                    f"codex exec failed with {return_code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
                )
            if not output_file.exists():
                raise AssertionError("codex did not write --output-last-message")
            expected_output = "hello" if scenario == "text" else "tool complete"
            actual_output = output_file.read_text(encoding="utf-8").rstrip("\n")
            if actual_output != expected_output:
                raise AssertionError(
                    f"unexpected last message: expected {expected_output!r}, got {actual_output!r}\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )
            rendered_output = stdout + stderr
            for canary in (LOCAL_KEY_CANARY, UPSTREAM_KEY_CANARY):
                if canary in rendered_output:
                    raise AssertionError("credential canary appeared in Codex stdout/stderr")
            if fake.errors:
                raise AssertionError(f"fake upstream validation errors: {fake.errors}")
            if fake.responses_posts:
                raise AssertionError("fake Chat upstream received a Responses POST")
            expected_chat_posts = 1 if scenario == "text" else 2
            if len(fake.chat_bodies) != expected_chat_posts:
                raise AssertionError(
                    f"expected {expected_chat_posts} Chat POSTs, got {len(fake.chat_bodies)}"
                )
            codex_model_gets = [
                record
                for record in fake.records
                if record["method"] == "GET"
                and record["path"] == "/v1/models"
                and record["query"].get("client_version") == EXPECTED_CODEX_VERSION
                and record.get("request_id") != "acceptance-preflight"
            ]
            print(
                f"PASS scenario={scenario} codex={EXPECTED_CODEX_VERSION} "
                f"chat_posts={len(fake.chat_bodies)} models_preflight=ok "
                f"codex_models_gets={len(codex_model_gets)}"
            )
        finally:
            fake_server.should_exit = True
            proxy_server.should_exit = True
            for task in server_tasks:
                if not task.done():
                    with suppress(TimeoutError):
                        await asyncio.wait_for(task, timeout=5)
            for task in server_tasks:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            fake_socket.close()
            proxy_socket.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("text", "tool"), required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    try:
        asyncio.run(run_scenario(arguments.scenario))
    except Exception as exc:
        print(f"FAIL scenario={arguments.scenario}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
