"""Agent 执行轨迹（Trace）：结构化 JSONL 持久化。

一次用户请求 = 一个 task_id；这次请求里的每个事件写成 JSONL 的一行：

    {"task_id": "...", "step": 3, "timestamp": "...", "event_type": "tool_result",
     "round": 0, "tool_name": "find_experiment_by_id", "arguments": {...},
     "status": "ok", "duration_ms": 1.7, "result_summary": "...", "error": null}

设计原则：
1. 写日志失败只打 warning，绝不让 Agent 主流程崩溃。
2. 写入前统一脱敏（API Key / Token / 密码等）并截断过长内容。
3. 路径通过 TRACE_LOG_PATH 配置，TRACE_ENABLED=false 可关闭落盘。

查看某次任务：python agent_trace.py <task_id> [trace文件路径]
"""
import json
import logging
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import get_settings

logger = logging.getLogger(__name__)

# 事件类型（集中定义，避免各处手写字符串拼错）
TASK_START = "task_start"
MODEL_RESPONSE = "model_response"
MODEL_ERROR = "model_error"
TOOL_CALL = "tool_call"
TOOL_RESULT = "tool_result"
FINAL_ANSWER = "final_answer"
TASK_END = "task_end"

REDACTED = "***REDACTED***"
_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|apikey|token|secret|password|passwd|authorization|access[_-]?key|cookie)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),                 # OpenAI/DashScope 风格 key
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}"),       # Authorization: Bearer xxx
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;\"']+"),
]

_write_lock = threading.Lock()


def truncate(text: Any, max_chars: int) -> Any:
    """超过 max_chars 的字符串截断，并标明被截掉了多少字符。"""
    if not isinstance(text, str) or max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"


def _redact_str(value: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret and len(secret) >= 6:
            value = value.replace(secret, REDACTED)
    for pattern in _SENSITIVE_VALUE_PATTERNS:
        value = pattern.sub(REDACTED, value)
    return value


def redact(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """递归脱敏：敏感字段名整值替换；字符串里出现的 key/token 模式也替换。"""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if isinstance(key, str) and _SENSITIVE_KEY.search(key):
                cleaned[key] = REDACTED
            else:
                cleaned[key] = redact(item, secrets)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        return _redact_str(value, secrets)
    return value


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


class TraceLogger:
    """记录一次 Agent 任务的全部事件。

    events 同时保存在内存里（方便 run_agent 直接返回 / 测试断言），
    并逐条追加写入 JSONL 文件（持久化，进程崩溃前写下的事件不会丢）。
    """

    def __init__(
        self,
        task_id: str | None = None,
        path: str | Path | None = None,
        enabled: bool | None = None,
        max_chars: int | None = None,
    ):
        settings = get_settings()
        self.task_id = task_id or uuid.uuid4().hex
        self.path = Path(path or settings.trace_log_path)
        self.enabled = settings.trace_enabled if enabled is None else enabled
        self.max_chars = settings.trace_max_chars if max_chars is None else max_chars
        self._secrets = tuple(s for s in (settings.dashscope_api_key,) if s)
        self.step = 0
        self.events: list[dict] = []
        self.write_errors = 0
        self._started = time.perf_counter()

    def log(
        self,
        event_type: str,
        *,
        round_idx: int | None = None,
        tool_name: str | None = None,
        arguments: Any = None,
        status: str | None = None,
        duration_ms: float | None = None,
        result_summary: Any = None,
        error: str | None = None,
        **extra: Any,
    ) -> dict | None:
        """记录一个事件。任何异常都会被吞掉并计数，保证不影响主流程。"""
        try:
            self.step += 1
            event = {
                "task_id": self.task_id,
                "step": self.step,
                "timestamp": _now_iso(),
                "event_type": event_type,
                "round": round_idx,
                "tool_name": tool_name,
                "arguments": arguments,
                "status": status,
                "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
                "result_summary": result_summary,
                "error": error,
            }
            event.update(extra)
            event = redact(event, self._secrets)
            event["result_summary"] = truncate(event["result_summary"], self.max_chars)
            event["error"] = truncate(event["error"], self.max_chars)
            self.events.append(event)
            self._write(event)
            return event
        except Exception:  # noqa: BLE001 - 日志绝不能拖垮 Agent
            self.write_errors += 1
            logger.warning("Failed to record trace event %s", event_type, exc_info=True)
            return None

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000

    def _write(self, event: dict) -> None:
        if not self.enabled:
            return
        try:
            line = json.dumps(event, ensure_ascii=False, default=str)
            with _write_lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:  # noqa: BLE001
            self.write_errors += 1
            logger.warning("Failed to write trace file %s", self.path, exc_info=True)


def load_trace(task_id: str, path: str | Path | None = None) -> list[dict]:
    """从 JSONL 文件中还原某个 task_id 的完整执行过程（按 step 排序）。"""
    path = Path(path or get_settings().trace_log_path)
    events = []
    if not path.exists():
        return events
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # 跳过被截断/损坏的行，不影响其他任务
            if event.get("task_id") == task_id:
                events.append(event)
    events.sort(key=lambda e: e.get("step", 0))
    return events


def format_trace(events: list[dict]) -> str:
    lines = []
    for e in events:
        parts = [f"#{e.get('step')}", e.get("event_type", "?")]
        if e.get("tool_name"):
            parts.append(f"tool={e['tool_name']}")
        if e.get("arguments") is not None:
            parts.append(f"args={json.dumps(e['arguments'], ensure_ascii=False)}")
        if e.get("status"):
            parts.append(f"status={e['status']}")
        if e.get("duration_ms") is not None:
            parts.append(f"{e['duration_ms']}ms")
        if e.get("error"):
            parts.append(f"error={e['error']}")
        lines.append("  ".join(parts))
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python agent_trace.py <task_id> [trace文件路径]")
        sys.exit(1)
    found = load_trace(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(format_trace(found) if found else "没有找到该 task_id 的记录")
