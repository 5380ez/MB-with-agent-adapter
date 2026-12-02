"""openJiuwen (openjiuwen) DeepAgent as a MobilityBench agent framework.

openJiuwen's ``agent-core`` SDK is Python-only: it has no CLI, and the agent is
built from a ``Model`` plus a ``DeepAgent`` whose MCP servers are declared
in-process. Each case is therefore run by a small child process
(``scripts/openjiuwen_driver.py``) under the dedicated ``.venv-ojw``
interpreter, which keeps openjiuwen out of the MobilityBench venv and confines
both its process-global callbacks and its stdio-MCP teardown error to the child.

The driver returns one JSON object per case:

    {"answer": str, "tool_calls": [{id, name, args, result}],
     "usage": {prompt_tokens, completion_tokens, total_tokens}, "error": str|None}

which this adapter maps onto the runner contract with ``standard_result`` so
that planning steps come from the real tool trajectory and ``intent`` comes from
the fenced JSON block the driver's system prompt requires.

Environment:
    OPENJIUWEN_PY      interpreter that has openjiuwen installed
                       (default: <repo>/.venv-ojw/bin/python)
    OPENJIUWEN_DRIVER  driver script (default: <repo>/scripts/openjiuwen_driver.py)
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from mobility_bench.agent.frameworks._cli_common import (
    MCP_SERVER,
    PROJECT_ROOT,
    VENV_PY,
    resolve_bin,
    standard_result,
)
from mobility_bench.agent.frameworks.base import BaseFramework
from mobility_bench.agent.frameworks.harness import harness_config

# openjiuwen lives in its own venv: its dependency set (transformers, pymilvus,
# dashscope, ...) is far heavier than the project venv and pulls conflicting pins.
OPENJIUWEN_PY = resolve_bin(
    "OPENJIUWEN_PY", str(PROJECT_ROOT / ".venv-ojw" / "bin" / "python")
)
OPENJIUWEN_DRIVER = resolve_bin(
    "OPENJIUWEN_DRIVER", str(PROJECT_ROOT / "scripts" / "openjiuwen_driver.py")
)

# This box exports OPENAI_BASE_URL/OPENAI_API_KEY/OPENAI_MODEL for the Qwen Code
# CLI; scrubbing them keeps openjiuwen from dialling a remote provider.
_STRIP_ENV = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_API_BASE")


class _OjwGraph:
    """Minimal ``.ainvoke(state)`` shim around the driver subprocess."""

    def __init__(self, framework: "OpenJiuwenFramework"):
        self._framework = framework

    async def ainvoke(self, state: dict[str, Any]) -> dict[str, Any]:
        return self._framework._run_once(state)


class OpenJiuwenFramework(BaseFramework):
    """openJiuwen DeepAgent with the MobilityBench sandbox MCP server mounted."""

    @property
    def name(self) -> str:
        return "openjiuwen"

    def build_graph(self) -> _OjwGraph:
        return _OjwGraph(self)

    def prepare_initial_state(self, query: str, context: str | None = None, **kwargs) -> dict[str, Any]:
        return {"query": query, "context": context}

    def _run_once(self, state: dict[str, Any]) -> dict[str, Any]:
        hc = harness_config("openjiuwen")
        model_config = self.model_config
        if model_config is None:
            raise RuntimeError("openjiuwen framework requires a model configuration")

        base_url = model_config.base_url.rstrip("/")
        model_name = model_config.roles.get("planner") or model_config.name
        timeout = int(getattr(model_config, "timeout", 0) or 0) or hc.timeout

        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        env["PYTHONUNBUFFERED"] = "1"

        with tempfile.TemporaryDirectory(prefix="ojw_") as tmp:
            query_file = Path(tmp) / "query.txt"
            context_file = Path(tmp) / "context.json"
            out_file = Path(tmp) / "result.json"
            query_file.write_text(state.get("query") or "", encoding="utf-8")
            context_file.write_text(
                json.dumps(state.get("context") or {}, ensure_ascii=False), encoding="utf-8"
            )

            cmd = [
                OPENJIUWEN_PY,
                OPENJIUWEN_DRIVER,
                "--query-file", str(query_file),
                "--context-file", str(context_file),
                "--out", str(out_file),
                "--model", model_name,
                "--api-base", base_url,
                "--api-key", model_config.api_key or "dummy",
                "--mcp-server", str(MCP_SERVER),
                "--mcp-python", str(VENV_PY),
                "--cwd", str(PROJECT_ROOT),
                "--max-iterations", str(hc.max_steps or 10),
                "--context-window", str(hc.context_window),
                "--llm-timeout", str(timeout),
            ]

            started = time.time()
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout + 120,
            )
            elapsed = time.time() - started

            payload: dict[str, Any] = {}
            if out_file.exists():
                try:
                    payload = json.loads(out_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = {}

            if not payload:
                tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                payload = {
                    "answer": "",
                    "tool_calls": [],
                    "usage": {},
                    "error": f"driver produced no result (exit {proc.returncode}): {tail}",
                }

            payload["_elapsed"] = elapsed
            payload["_returncode"] = proc.returncode
            return {
                "query": state.get("query", ""),
                "context": state.get("context"),
                "_openjiuwen": payload,
            }

    def extract_result(self, final_state: dict[str, Any]) -> dict[str, Any]:
        ojw = final_state.get("_openjiuwen") or {}
        answer = ojw.get("answer") or ""
        result = standard_result(
            final_message=answer,
            reasoning=[],
            tool_calls=ojw.get("tool_calls") or [],
            usage=ojw.get("usage") or {},
            query=final_state.get("query", ""),
        )
        if ojw.get("error"):
            result.setdefault("planner_training_data", {})["thinking"] = (
                f"openjiuwen error: {ojw['error']}"
            )
        return result
