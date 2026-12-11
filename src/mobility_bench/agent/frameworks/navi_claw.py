"""navi-claw HTTP gateway as a MobilityBench agent framework.

navi-claw is a TypeScript agent gateway that owns the full agent loop. This
adapter starts one isolated gateway per process (temporary cwd, free port) and
drives each case through ``POST /chat``. The gateway mounts the same sandbox
MCP server (``mcp_server/sandbox_tools.py``) the other harnesses use, so the
model sees the nine deterministic replay tools and the tool trajectory is
directly comparable.

Isolation details, mirroring the openclaw adapter:

* navi-claw reads ``./.navi-claw/naviclaw.jsonc`` relative to cwd, so each
  server runs in its own temp directory and never shares sessions or auth.
* ``NAVICLAW_TOOL_MODE=raw_mcp`` makes navi-claw expose the mounted MCP tools
  under their original names and skip the navigation domain tools; skills are
  disabled in the per-run config so the navigation SKILL.md is not injected.
* The MB prompt is the entire user message; the gateway's generic agent system
  prompt supplies only the tool-use scaffolding.

The runner contract (see ``runner/batch.py::_run_with_graph``) requires an
object with ``ainvoke(state)``, plus ``prepare_initial_state`` and
``extract_result`` returning ``plan_result``, ``planner_training_data``,
``worker_training_data`` and ``token_usage``.
"""

import atexit
import hashlib
import json
import logging
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from mobility_bench.agent.frameworks._cli_common import (
    MCP_SERVER,
    VENV_PY,
    build_prompt,
    resolve_bin,
    standard_result,
    strip_mcp_prefix,
)
from mobility_bench.agent.frameworks.base import BaseFramework
from mobility_bench.agent.frameworks.harness import harness_config

logger = logging.getLogger(__name__)

# navi-claw checkout; override with NAVICLAW_DIR. The server is launched from a
# prebuilt ``dist/index.js`` (run ``pnpm build`` after changing the sources).
NAVICLAW_DIR = Path(resolve_bin("NAVICLAW_DIR", "/mnt/workspace/navi-claw"))
NAVICLAW_ENTRY = Path(
    os.environ.get("NAVICLAW_ENTRY", str(NAVICLAW_DIR / "dist" / "index.js"))
)
NAVICLAW_NODE = resolve_bin("NAVICLAW_NODE", "node")

# navi-claw's navigation tools call https://restapi.amap.com directly; this
# local facsimile answers the same six endpoints from the sandbox replay data.
AMAP_REST_BASE = os.environ.get("NAVICLAW_AMAP_REST_BASE", "http://127.0.0.1:18783")

_STARTUP_TIMEOUT = 120.0
_STOP_TIMEOUT = 10.0
_AUTH_USER = "mb_agent"
_AUTH_PASSWORD = "mb-agent-password"


def _bare_tool_name(name: str) -> str:
    """Reduce navi-claw's qualified MCP name to the bare tool name.

    navi-claw reports MCP tools as ``mcp_<server>__<tool>``; some paths may
    already carry the ``mcp__`` form that :func:`strip_mcp_prefix` handles. The
    tool metric's ground truth uses the bare name, so both are stripped here.
    """
    return strip_mcp_prefix(name).split("__", 1)[-1]


def _parse_args(text: Any) -> dict:
    """Parse a tool call's JSON argument string, keeping malformed input visible."""
    try:
        value = json.loads(text or "{}")
    except (json.JSONDecodeError, TypeError):
        return {"raw": text}
    return value if isinstance(value, dict) else {"value": value}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _NaviClawServer:
    """One navi-claw gateway process, shared by all cases in this mbench run."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        max_steps: int,
        max_output_tokens: int,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_steps = max_steps
        self.max_output_tokens = max_output_tokens

        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._workdir: str = ""
        self._log = None
        self._token = ""
        self._port = 0
        self._error = ""
        self._closed = False
        atexit.register(self.stop)

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def chat(self, prompt: str) -> dict:
        self._ensure_started()
        hc = harness_config("navi_claw")
        response = httpx.post(
            f"{self.origin}/chat",
            headers={"Authorization": f"Bearer {self._token}"},
            json={
                "message": prompt,
                "title": "mobilitybench",
                "toolUseStrategy": "auto",
            },
            timeout=hc.timeout,
        )
        if response.status_code >= 400:
            try:
                detail: Any = response.json()
            except ValueError:
                detail = response.text
            raise RuntimeError(
                f"navi-claw chat HTTP {response.status_code}: {detail}\n"
                f"server log:\n{self._log_tail()}"
            )
        frame = response.json()
        if not frame.get("ok", False):
            raise RuntimeError(
                f"navi-claw chat failed: {frame}\n"
                f"server log:\n{self._log_tail()}"
            )
        result = frame.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(f"navi-claw chat returned no result: {frame}")
        return result

    # ---------------------------------------------------------------- lifecycle
    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("navi-claw server has already been stopped")
        if self._error:
            raise RuntimeError(self._error)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            if self._proc is not None:
                self._error = (
                    "navi-claw exited unexpectedly:\n" + self._log_tail()
                )
                raise RuntimeError(self._error)
            self._start_locked()

    def _start_locked(self) -> None:
        if not NAVICLAW_ENTRY.is_file():
            raise FileNotFoundError(
                f"navi-claw entry not found: {NAVICLAW_ENTRY}. "
                f"Run `pnpm build` in {NAVICLAW_DIR} first."
            )

        self._workdir = tempfile.mkdtemp(prefix="mobilitybench_navi_claw_")
        workdir = Path(self._workdir)
        self._port = _free_port()

        config_dir = workdir / ".navi-claw"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "naviclaw.jsonc").write_text(
            self._config(), encoding="utf-8"
        )

        self._log = open(workdir / "server.log", "w", encoding="utf-8")
        env = {
            **os.environ,
            # Mount the sandbox's nine tools over MCP so the benchmark prompt's
            # tool names resolve; navi-claw's own amap_* tools stay available
            # on top of this (they run through the REST facsimile below).
            "NAVICLAW_EXPOSE_RAW_MCP_TO_AGENT": "1",
            # Swap the live Amap web service for the sandbox facsimile.
            "NAVICLAW_AMAP_REST_BASE": AMAP_REST_BASE,
            "NAVICLAW_AMAP_REST_KEY": "sandbox",
            # Long tool trajectories (POI lists, route payloads) otherwise grow
            # past the 32768-token serving window after a few steps.
            "NAVICLAW_CONTEXT_BUDGET_CHARS": "16000",
            "NAVICLAW_TOOL_RESULT_MAX_CHARS": "8000",
            # The default agent-runtime prompt encourages prose answers. The
            # benchmark contract needs a single JSON object, so pin the
            # system prompt for this run.
            "NAVICLAW_SYSTEM_PROMPT": (
                "你是移动出行任务助手。严格遵循用户消息中的输出格式："
                "用户要求只输出 JSON 时，最终回答必须是一个合法 JSON 对象，"
                "不要输出解释、Markdown 或代码块。需要时调用提供的工具，"
                "不要编造工具未返回的地点、路线或属性。"
            ),
        }
        try:
            self._seed_auth_user()
            self._proc = subprocess.Popen(
                [NAVICLAW_NODE, str(NAVICLAW_ENTRY)],
                cwd=self._workdir,
                env=env,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._wait_healthy()
            self._authenticate()
        except Exception as exc:
            self._error = f"failed to start navi-claw: {exc}"
            self._terminate()
            raise RuntimeError(self._error) from exc

    def _config(self) -> str:
        workdir = Path(self._workdir)
        config = {
            "server": {"host": "127.0.0.1", "port": self._port},
            "paths": {"dataDir": str(workdir / "data")},
            "llm": {
                "provider": "openai",
                "model": self.model,
                "apiKey": self.api_key,
                "baseURL": self.base_url,
                "temperature": 0.2,
                # Leave room for the accumulated tool trajectory inside a
                # 32768-token serving window.
                "maxOutputTokens": min(self.max_output_tokens, 8192),
                "toolUseStrategy": "auto",
            },
            "mcp": {
                "sandbox": {
                    "transport": "stdio",
                    "command": str(VENV_PY),
                    "args": [str(MCP_SERVER)],
                }
            },
            "navigation": {
                # One classify-then-execute call: short single-destination
                # requests skip the agent, longer ones go to the main model.
                "localClassifier": True,
                "localClassifierMaxChars": 15,
            },
            "agent": {
                "runtime": {
                    "maxSteps": self.max_steps,
                    # Each case is a fresh gateway session; no history carry-over.
                    "recentTranscriptTurns": 0,
                }
            },
            "skills": {"enabled": False, "dir": str(NAVICLAW_DIR / "skills")},
        }
        return json.dumps(config, ensure_ascii=False, indent=2)

    def _wait_healthy(self) -> None:
        deadline = time.time() + _STARTUP_TIMEOUT
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"navi-claw exited during startup "
                    f"(code {self._proc.returncode}):\n{self._log_tail()}"
                )
            try:
                response = httpx.get(f"{self.origin}/health", timeout=2.0)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise RuntimeError(
            f"navi-claw did not become healthy within {_STARTUP_TIMEOUT:.0f}s:\n"
            f"{self._log_tail()}"
        )

    def _seed_auth_user(self) -> None:
        """Pre-create the gateway account.

        On this branch ``/auth/register`` requires a real SMS verification
        code, so the adapter seeds the SQLite auth database itself and logs in
        with a fixed local credential.
        """
        auth_dir = Path(self._workdir) / "data" / "auth"
        auth_dir.mkdir(parents=True, exist_ok=True)
        salt = os.urandom(16).hex()
        derived = hashlib.scrypt(
            _AUTH_PASSWORD.encode(), salt=salt.encode(), n=16384, r=8, p=1, dklen=64
        ).hex()
        now = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        with sqlite3.connect(auth_dir / "auth.sqlite3") as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    display_name TEXT,
                    phone TEXT,
                    phone_verified_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO users VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    _AUTH_USER,
                    derived,
                    salt,
                    "mobilitybench",
                    None,
                    None,
                    now,
                    now,
                ),
            )
            conn.commit()

    def _authenticate(self) -> None:
        response = httpx.post(
            f"{self.origin}/auth/login",
            json={"username": _AUTH_USER, "password": _AUTH_PASSWORD},
            timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload.get("accessToken") if isinstance(payload, dict) else None
        if not token:
            raise RuntimeError(f"navi-claw auth returned no accessToken: {payload}")
        self._token = token

    def _log_tail(self, limit: int = 4000) -> str:
        if self._log is None:
            return ""
        try:
            self._log.flush()
            text = Path(self._log.name).read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            return ""
        return text[-limit:]

    def _terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(timeout=_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._terminate()
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None
            if self._workdir:
                shutil.rmtree(self._workdir, ignore_errors=True)
                self._workdir = ""


# One gateway per process is enough: the batch runner creates a fresh framework
# object per case, but all cases share the same model endpoint and MCP server.
_SERVERS: dict[tuple, _NaviClawServer] = {}
_SERVERS_LOCK = threading.Lock()


def _get_server(**kwargs: Any) -> _NaviClawServer:
    key = (
        str(NAVICLAW_DIR),
        kwargs["base_url"],
        kwargs["model"],
        kwargs["api_key"],
    )
    with _SERVERS_LOCK:
        server = _SERVERS.get(key)
        if server is None:
            server = _NaviClawServer(**kwargs)
            _SERVERS[key] = server
        return server


class _NaviClawGraph:
    """Minimal async graph exposing ``ainvoke`` for the batch runner."""

    def __init__(self, framework: "NaviClawFramework"):
        self._fw = framework

    async def ainvoke(self, initial_state: dict) -> dict:
        return self._fw.run_navi_claw(initial_state)


class NaviClawFramework(BaseFramework):
    """Framework that drives a navi-claw gateway as the agent under test."""

    @property
    def name(self) -> str:
        return "navi_claw"

    def build_graph(self) -> Any:
        return _NaviClawGraph(self)

    def prepare_initial_state(
        self, query: str, context: str | None = None, **kwargs
    ) -> dict[str, Any]:
        state = {"query": query, "context": context}
        state.update(kwargs)
        return state

    # --------------------------------------------------------------- navi-claw
    def _model_name(self) -> str:
        if self.model_config and self.model_config.roles:
            return self.model_config.roles.get("planner") or self.model_config.name
        return self.model_config.name if self.model_config else "qwen3.5-4b"

    def _base_url(self) -> str:
        url = (
            self.model_config.base_url if self.model_config else ""
        ) or "http://localhost:8000/v1"
        return url.rstrip("/")

    def _api_key(self) -> str:
        return (self.model_config.api_key if self.model_config else "") or "dummy"

    def _server(self) -> _NaviClawServer:
        hc = harness_config("navi_claw")
        return _get_server(
            base_url=self._base_url(),
            model=self._model_name(),
            api_key=self._api_key(),
            max_steps=hc.max_steps or 24,
            max_output_tokens=hc.max_output_tokens,
        )

    def run_navi_claw(self, state: dict) -> dict:
        prompt = build_prompt(state)
        started = time.time()
        result = self._server().chat(prompt)
        state["_navi_claw"] = {
            "result": result,
            "elapsed": time.time() - started,
        }
        return state

    # ---------------------------------------------------------------- mapping
    def extract_result(self, final_state: dict) -> dict[str, Any]:
        nc = final_state.get("_navi_claw") or {}
        result = nc.get("result") or {}

        tool_calls: list[dict] = []
        for call in result.get("toolCalls") or []:
            if not isinstance(call, dict):
                continue
            error = call.get("error")
            tool_calls.append({
                "id": call.get("id", ""),
                "name": _bare_tool_name(str(call.get("name", ""))),
                "args": _parse_args(call.get("argumentsText")),
                "result": error if error is not None else call.get("output"),
            })

        reasoning = [
            str(item.get("text", ""))
            for item in (result.get("reasoning") or [])
            if isinstance(item, dict)
        ]

        return standard_result(
            final_message=str(result.get("outputText") or ""),
            reasoning=reasoning,
            tool_calls=tool_calls,
            usage=result.get("usage") or {},
            query=final_state.get("query", ""),
        )
