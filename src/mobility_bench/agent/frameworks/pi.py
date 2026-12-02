"""Pi coding agent (``pi``) as a MobilityBench agent framework.

Drives ``@earendil-works/pi-coding-agent`` 1.6.1 (bin ``pi``) as the
agent-under-test against a local OpenAI-compatible endpoint (vLLM). The nine
sandbox tools are exposed through the same MCP server every other harness uses,
registered with ``--exposure direct``:

That flag matters. pi's default ``codemode`` exposure wraps MCP tools behind a
``codemode`` tool that runs JavaScript, and a small local model then writes the
coordinates itself — measured 2026-11-26: one call to ``codemode``, invented
hospital lat/lng and a fabricated "4 km" route, while the real replay data says
22.5 km. With ``direct`` the model calls ``query_poi`` / ``bicycling_route`` and
gets the sandbox's answer.

``--no-builtin-tools`` disables pi's read/bash/edit/write tools so the tool
trajectory contains only the nine sandbox tools and the tool metric stays
comparable with the other harnesses.

Each case gets its own ``PI_CODING_AGENT_DIR`` (pi's per-agent config
directory, i.e. the equivalent of ``CODEX_HOME``) holding that case's
``models.json`` and ``mcp.json``, so concurrent cases cannot see each other's
sessions or MCP registration.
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
    build_prompt,
    normalize_usage,
    resolve_bin,
    standard_result,
    strip_mcp_prefix,
)
from mobility_bench.agent.frameworks.base import BaseFramework
from mobility_bench.agent.frameworks.harness import harness_config

# Installed into the persistent harness tree, next to the claude/dsh binaries.
PI_BIN = resolve_bin(
    "PI_BIN", "/mnt/workspace/.local/share/agent-harnesses/bin/pi"
)

# This box exports OPENAI_BASE_URL/OPENAI_API_KEY/OPENAI_MODEL for the Qwen Code
# CLI; scrub them so pi can only reach the endpoint we configure.
_STRIP_ENV = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_API_BASE")


class _PiGraph:
    """Minimal async graph exposing ``ainvoke`` for the batch runner."""

    def __init__(self, framework: "PiFramework"):
        self._fw = framework

    async def ainvoke(self, initial_state: dict) -> dict:
        return self._fw.run_pi(initial_state)


class PiFramework(BaseFramework):
    """Framework that drives the pi coding-agent CLI as the agent under test."""

    @property
    def name(self) -> str:
        return "pi"

    def build_graph(self) -> Any:
        return _PiGraph(self)

    def prepare_initial_state(self, query: str, context: str | None = None, **kwargs) -> dict[str, Any]:
        state = {"query": query, "context": context}
        state.update(kwargs)
        return state

    # --------------------------------------------------------------------- pi
    def _model_name(self) -> str:
        if self.model_config and self.model_config.roles:
            return self.model_config.roles.get("planner") or self.model_config.name
        return self.model_config.name if self.model_config else "qwen3-4b"

    def _models_json(self, context_window: int) -> str:
        provider = {
            "baseUrl": (self.model_config.base_url if self.model_config else "").rstrip("/"),
            "api": "openai-completions",
            "apiKey": (self.model_config.api_key if self.model_config else "") or "dummy",
            "models": [{
                "id": self._model_name(),
                "contextWindow": context_window,
                "maxTokens": 4096,
            }],
        }
        return json.dumps({"providers": {"local": provider}}, ensure_ascii=False)

    def _mcp_json(self) -> str:
        server = {
            "command": str(VENV_PY),
            "args": [str(MCP_SERVER)],
            "cwd": str(PROJECT_ROOT),
            # direct: expose the nine tools; codemode (default) hides them behind
            # a JS runner that the model then fills with invented coordinates.
            "exposure": "direct",
        }
        return json.dumps({"mcpServers": {"sandbox": server}}, ensure_ascii=False)

    def run_pi(self, state: dict) -> dict:
        hc = harness_config("pi")
        prompt = build_prompt(state)

        with tempfile.TemporaryDirectory(prefix="pi_agent_") as agent_dir:
            (Path(agent_dir) / "models.json").write_text(
                self._models_json(hc.context_window), encoding="utf-8"
            )
            (Path(agent_dir) / "mcp.json").write_text(self._mcp_json(), encoding="utf-8")

            env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
            env["PI_CODING_AGENT_DIR"] = agent_dir
            env["PI_OFFLINE"] = "1"

            cmd = [
                PI_BIN,
                "-p",
                "--offline",
                "--no-builtin-tools",
                "--no-session",
                "--mode", "json",
                "--provider", "local",
                "--model", self._model_name(),
                prompt,
            ]
            started = time.time()
            events: list[dict] = []
            capped = False
            tool_calls = 0
            max_calls = hc.max_steps or 20
            stderr_path = Path(agent_dir) / "stderr.log"

            # pi has no turn/step cap of its own: a weak model can call the same
            # tool dozens of times (measured: 60+ identical bicycling_route calls
            # in one case, 1.77M input tokens) and only then emit a non-JSON
            # answer. Stream the event log and stop the child at the call budget
            # the prompt already states, so a runaway case ends like react's
            # iteration cap instead of burning the run.
            with open(stderr_path, "w", encoding="utf-8") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=err_fh,
                    text=True,
                    env=env,
                    bufsize=1,
                )
                deadline = started + hc.timeout
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    if time.time() > deadline:
                        proc.kill()
                        break
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    events.append(event)
                    if event.get("type") == "tool_execution_start":
                        tool_calls += 1
                        if tool_calls > max_calls:
                            capped = True
                            proc.kill()
                            break
                try:
                    code = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    code = -1
            elapsed = time.time() - started
            stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
            stdout = "\n".join(json.dumps(e, ensure_ascii=False) for e in events)

        state["_pi"] = {
            "events": events,
            "capped": capped,
            "stderr": stderr[-4000:],
            "exit": code,
            "elapsed": elapsed,
        }
        return state

    # ---------------------------------------------------------------- mapping
    def extract_result(self, final_state: dict) -> dict[str, Any]:
        pi_state = final_state.get("_pi", {})
        events = pi_state.get("events", [])

        assistant_texts: list[str] = []
        tool_calls: list[dict] = []
        by_id: dict[str, dict] = {}
        usage_in = 0
        usage_out = 0
        usage_total = 0

        for event in events:
            etype = event.get("type")
            if etype == "tool_execution_start":
                call = {
                    "id": event.get("toolCallId") or f"call_{len(tool_calls)}",
                    "name": strip_mcp_prefix(event.get("toolName") or ""),
                    "args": event.get("args") or {},
                    "result": "",
                }
                tool_calls.append(call)
                by_id[call["id"]] = call
            elif etype == "tool_execution_end":
                call = by_id.get(event.get("toolCallId") or "")
                if call is not None:
                    call["result"] = event.get("result")
            elif etype == "message_end":
                message = event.get("message") or {}
                if message.get("role") != "assistant":
                    continue
                text = "".join(
                    part.get("text", "")
                    for part in (message.get("content") or [])
                    if isinstance(part, dict) and part.get("type") == "text"
                )
                if text.strip():
                    assistant_texts.append(text)
                usage = message.get("usage") or {}
                usage_in += int(usage.get("input", 0) or 0)
                usage_out += int(usage.get("output", 0) or 0)
                usage_total += int(usage.get("totalTokens", 0) or 0)

        final_message = assistant_texts[-1] if assistant_texts else ""
        usage = normalize_usage({
            "input_tokens": usage_in,
            "output_tokens": usage_out,
            "total_tokens": usage_total or (usage_in + usage_out),
        })

        result = standard_result(
            final_message=final_message,
            reasoning=assistant_texts[:-1],
            tool_calls=tool_calls,
            usage=usage,
            query=final_state.get("query", ""),
        )
        if pi_state.get("exit") not in (0, None):
            result.setdefault("planner_training_data", {})["thinking"] = (
                f"pi exit={pi_state.get('exit')}: {pi_state.get('stderr', '')[:500]}"
            )
        return result
