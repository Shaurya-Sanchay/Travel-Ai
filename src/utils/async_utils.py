"""
Helpers for calling async MCP tools from the synchronous graph nodes.

app.py applies nest_asyncio, which is what makes asyncio.run() safe to
call from inside FastAPI's already-running event loop.
"""

import asyncio
import re
from typing import Any, Awaitable, TypeVar

T = TypeVar("T")

_INJECTION_RE = re.compile(
    r"(?:ignore (?:all |any )?(?:previous|above|prior) instructions|"
    r"disregard (?:the )?(?:system|previous) prompt|"
    r"you are now (?:in )?developer mode|<\|?(?:im_start|system)\|?>)",
    re.IGNORECASE,
)


def run_async(coroutine: Awaitable[T]) -> T:
    """Run a coroutine to completion from synchronous code."""

    return asyncio.run(coroutine)


def bump_llm_calls(state: dict, count: int = 1) -> int:
    """Return the LLM call increment (summed via operator.add reducer in TravelState)."""

    _ = state
    return int(count)


def sanitize_untrusted_text(value: Any, limit: int) -> str:
    """Strip common prompt-injection directives and truncate untrusted external data."""

    cleaned = _INJECTION_RE.sub("[filtered]", str(value))
    return cleaned[:limit]


def truncate(value: Any, limit: int) -> str:
    """Stringify a tool payload and clip it so prompts stay within budget."""

    return str(value)[:limit]
