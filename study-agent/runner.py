"""
ADK Runner Helper
=================
Provides thread-safe, synchronous wrappers around the async ADK InMemoryRunner.

Why a thread-pool approach?
  Streamlit runs in a regular synchronous context. asyncio.run() creates a
  fresh event loop per call, but it errors if called from within an already-
  running loop (e.g. some Streamlit versions or pytest-asyncio). Running the
  coroutine in a dedicated background thread with its own event loop avoids
  that entirely and keeps calls blocking (safe for Streamlit widgets).
"""

import asyncio
import concurrent.futures
import json
import logging
from typing import Any, Dict, Optional, Type, Tuple

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Single reusable thread-pool executor (max 4 workers is enough for a
# single-user Streamlit app; increase if needed for multi-user deployments).
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4)


# ---------------------------------------------------------------------------
# Internal async implementation
# ---------------------------------------------------------------------------

async def _run_agent_async(
    agent: Agent,
    message: str,
    state: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Core async runner.

    Returns:
        (response_text, final_session_state)
    """
    runner = InMemoryRunner(agent=agent, app_name="study_agent")

    session = await runner.session_service.create_session(
        app_name="study_agent",
        user_id="student_user",
        state=state or {},
    )

    user_content = Content(role="user", parts=[Part(text=message)])
    response_parts: list[str] = []

    async for event in runner.run_async(
        user_id="student_user",
        session_id=session.id,
        new_message=user_content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    response_parts.append(part.text)

    # Retrieve session state after the run (holds output_key values)
    final_session = await runner.session_service.get_session(
        app_name="study_agent",
        user_id="student_user",
        session_id=session.id,
    )
    final_state: Dict[str, Any] = {}
    if final_session and hasattr(final_session, "state"):
        final_state = dict(final_session.state)

    return "".join(response_parts), final_state


def _run_in_thread(coro) -> Any:
    """
    Execute a coroutine in a background thread that owns its own event loop.
    This is the safest pattern for calling async code from Streamlit.
    """
    def _worker():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    future = _EXECUTOR.submit(_worker)
    return future.result(timeout=180)  # 3-minute hard timeout


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_agent(
    agent: Agent,
    message: str,
    state: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Run an ADK agent and return the plain-text response.

    Args:
        agent:   An instantiated ADK Agent.
        message: The user message / prompt.
        state:   Optional initial session state dict.

    Returns:
        The agent's final text response, or an error string starting with "Error:".
    """
    try:
        response_text, _ = _run_in_thread(_run_agent_async(agent, message, state))
        return response_text or "The agent returned an empty response."
    except Exception as exc:
        logger.exception("Agent execution failed")
        return f"Error: {exc}"


def run_agent_structured(
    agent: Agent,
    message: str,
    output_key: str,
    schema_class: Type[BaseModel],
    state: Optional[Dict[str, Any]] = None,
) -> Optional[BaseModel]:
    """
    Run an ADK agent that has output_schema set and return the parsed
    Pydantic model instance.

    The function first tries to read the value from session.state[output_key]
    (most reliable when output_key is set on the agent). If that is not
    available it falls back to parsing the response text directly as JSON.

    Args:
        agent:        An instantiated ADK Agent with output_schema set.
        message:      The user message / prompt.
        output_key:   The agent's output_key string (e.g. "pdf_summary").
        schema_class: The Pydantic model class to instantiate.
        state:        Optional initial session state dict.

    Returns:
        A parsed Pydantic model instance, or None on failure.
    """
    try:
        response_text, final_state = _run_in_thread(
            _run_agent_async(agent, message, state)
        )
    except Exception as exc:
        logger.exception("Structured agent execution failed")
        return None

    # ── Attempt 1: read from session state (preferred) ──────────────────────
    state_value = final_state.get(output_key)
    if state_value is not None:
        try:
            if isinstance(state_value, schema_class):
                return state_value
            if isinstance(state_value, dict):
                return schema_class(**state_value)
            if isinstance(state_value, str):
                return schema_class(**json.loads(state_value))
        except Exception:
            logger.debug("Could not parse state value; falling back to response text.")

    # ── Attempt 2: parse response text as JSON ───────────────────────────────
    if not response_text:
        logger.error("Agent returned no text and no state value.")
        return None

    json_text = response_text.strip()

    # Strip markdown code fences if present
    if "```json" in json_text:
        start = json_text.find("```json") + 7
        end = json_text.find("```", start)
        json_text = json_text[start:end].strip()
    elif json_text.startswith("```"):
        start = json_text.find("\n") + 1
        end = json_text.rfind("```")
        json_text = json_text[start:end].strip()

    try:
        data = json.loads(json_text)
        return schema_class(**data)
    except Exception as exc:
        logger.error("JSON parse failed: %s\nResponse snippet: %.500s", exc, response_text)
        return None
