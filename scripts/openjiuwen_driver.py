"""One-shot openJiuwen runner used by MobilityBench's ``openjiuwen`` harness.

Runs under the dedicated ``.venv-ojw`` interpreter (openjiuwen is not a
dependency of the MobilityBench venv). Reads a query, drives a DeepAgent with
the MobilityBench sandbox MCP server mounted over stdio, and writes one JSON
object describing the answer, the tool trajectory and the token usage.

Why a subprocess driver instead of in-process: openjiuwen registers tool/LLM
callbacks on a process-global ``Runner.callback_framework`` and its stdio MCP
client raises ``RuntimeError: Attempted to exit cancel scope ...`` at teardown.
A child process per case keeps records from different cases from mixing under
``-p 48`` and confines the teardown noise to the child.
"""

import argparse
import asyncio
import json
import sys
import traceback

from openjiuwen.core.foundation.llm import Model
from openjiuwen.core.foundation.llm.schema.config import (
    ModelClientConfig,
    ModelRequestConfig,
)
from openjiuwen.core.foundation.tool import McpServerConfig
from openjiuwen.core.runner import Runner
from openjiuwen.core.runner.callback.events import LLMCallEvents, ToolCallEvents
from openjiuwen.harness.factory import create_deep_agent

INTENT_LABELS = (
    "地点查询、位置查询、附近周边搜索、天气查询、拥堵、距离、出发时间、路线规划"
)

SYSTEM_PROMPT = f"""你是出行规划助手。只能通过提供的工具查询地点、路线、天气、路况信息，
不要编造坐标、路线或距离。回答用中文，先给出结论和关键信息（距离、耗时、途经道路）。

在回答的最后，必须追加一个 ```json 代码块，且只包含这三个字段：
{{"intent": "<标签>", "route_index": "<索引>", "route_info": "<可选说明>"}}

- intent 从「{INTENT_LABELS}」中选一个，每轮都要填。
- route_index 只有路线任务需要：填你最终选定路线在工具返回方案中的序号（从 0 开始，字符串）；
  工具给了多条路线时必须选一条；没有可用路线或无法确定时填 "-1"；非路线任务填 ""。
- route_info 可留空。
"""


REMINDER = (
    "\n\n回答的最后必须追加一个 ```json 代码块（不要省略），内容形如 "
    '{"intent": "路线规划", "route_index": "0", "route_info": ""}；'
    "intent 只能从「" + INTENT_LABELS + "」里选一个，route_index 规则见系统提示。"
)


def _first_args(inputs):
    """openjiuwen passes ``(({args},), {kwargs})`` to tool callbacks."""
    try:
        head = inputs[0]
        if isinstance(head, (list, tuple)) and head:
            head = head[0]
        if isinstance(head, dict):
            return head
    except Exception:  # noqa: BLE001
        pass
    return {}


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        json.dumps(value)
        return value
    except Exception:  # noqa: BLE001
        return repr(value)


async def run(args) -> dict:
    with open(args.query_file, encoding="utf-8") as fh:
        query = fh.read().strip()

    # The dataset's `context` carries the user's current coordinates and city;
    # without it the agent cannot resolve a route origin and asks the user
    # instead of routing (measured 2026-11-23: 928/2,988 route cases unanswerable).
    context_text = ""
    if args.context_file:
        try:
            with open(args.context_file, encoding="utf-8") as fh:
                ctx = json.load(fh)
        except Exception:  # noqa: BLE001
            ctx = None
        if isinstance(ctx, dict) and ctx:
            lines = []
            loc = ctx.get("user_current_location")
            if loc:
                lines.append(f"- 用户当前位置（经纬度）：{loc}")
            if ctx.get("city"):
                lines.append(f"- 城市：{ctx['city']}")
            if ctx.get("start_datetime"):
                lines.append(f"- 出发时间：{ctx['start_datetime']}")
            if lines:
                context_text = "## 上下文\n" + "\n".join(lines) + "\n\n"

    query = context_text + query + REMINDER

    tool_calls = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage_calls = 0
    final_text = ""

    async def on_tool_finished(**kwargs):
        tool_calls.append({
            "id": kwargs.get("tool_id") or f"call_{len(tool_calls)}",
            "name": kwargs.get("tool_name") or "",
            "args": _first_args(kwargs.get("inputs")),
            "result": _jsonable(kwargs.get("result")),
        })

    async def on_llm_output(**kwargs):
        nonlocal usage_calls, final_text
        meta = kwargs.get("usage")
        if meta is not None:
            try:
                usage["prompt_tokens"] += int(getattr(meta, "input_tokens", 0) or 0)
                usage["completion_tokens"] += int(getattr(meta, "output_tokens", 0) or 0)
                usage["total_tokens"] += int(getattr(meta, "total_tokens", 0) or 0)
                usage_calls += 1
            except Exception:  # noqa: BLE001
                pass
        text = kwargs.get("response")
        if isinstance(text, str) and text.strip() and not kwargs.get("tool_calls"):
            final_text = text

    fw = Runner.callback_framework
    await fw.register(ToolCallEvents.TOOL_CALL_FINISHED, on_tool_finished)
    await fw.register(LLMCallEvents.LLM_OUTPUT, on_llm_output)

    client = ModelClientConfig(
        client_provider="OpenAI",
        api_key=args.api_key,
        api_base=args.api_base,
        timeout=float(args.llm_timeout),
        verify_ssl=False,
    )
    request = ModelRequestConfig(
        model=args.model,
        temperature=0.1,
        max_tokens=2048,
        context_window=args.context_window,
    )
    agent = create_deep_agent(
        Model(client, request),
        system_prompt=SYSTEM_PROMPT,
        mcps=[McpServerConfig(
            server_name="sandbox",
            server_path=args.mcp_server,
            client_type="stdio",
            params={
                "command": args.mcp_python,
                "args": [args.mcp_server],
                "env": dict(**__import__("os").environ),
                "cwd": args.cwd,
                "timeout_s": 120,
            },
        )],
        max_iterations=args.max_iterations,
        restrict_to_work_dir=False,
    )

    result = await agent.invoke({"query": query})
    answer = ""
    if isinstance(result, dict):
        answer = result.get("output") or ""
    if not answer:
        answer = final_text

    return {
        "answer": answer,
        "result_type": (result or {}).get("result_type") if isinstance(result, dict) else None,
        "tool_calls": tool_calls,
        "usage": usage,
        "llm_calls": usage_calls,
        "iterations": len(tool_calls),
        "error": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-file", required=True)
    parser.add_argument("--context-file", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="dummy")
    parser.add_argument("--mcp-server", required=True)
    parser.add_argument("--mcp-python", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--llm-timeout", type=float, default=600.0)
    args = parser.parse_args()

    payload = None
    try:
        payload = asyncio.run(run(args))
    except RuntimeError as exc:
        if "cancel scope" in str(exc):
            # Known anyio teardown race in the stdio MCP client; the answer (if
            # any) is already lost by then, so record it as a clean failure.
            payload = {"answer": "", "tool_calls": [], "usage": {},
                       "error": f"mcp_teardown: {exc}"}
        else:
            payload = {"answer": "", "tool_calls": [], "usage": {},
                       "error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001
        payload = {"answer": "", "tool_calls": [], "usage": {},
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()[-2000:]}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, default=str)
    return 0 if not payload.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
