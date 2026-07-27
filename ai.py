"""
ai.py
=====
LLM client abstraction for the OmniData-Factory pipeline.

Classes
-------
BaseAIClient  – Abstract interface; implement this to add any provider.
MockAIClient  – Deterministic offline stub (no API key needed).
LiteLLMAIClient – Real multi-provider client via ``litellm``.
                  Supports OpenAI, Anthropic, Google Gemini, Ollama, Azure,
                  and 100+ other providers through a unified interface.

Usage
-----
::

    # Offline stub (default in bot.py)
    client = MockAIClient()

    # Real provider — set the appropriate env var first
    # OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, etc.
    client = LiteLLMAIClient(model="openai/gpt-4o-mini", timeout=30.0)
    client = LiteLLMAIClient(model="ollama/mistral")   # local Ollama

    result = await client.generate(chunk, template)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from exceptions import ProcessingError
from models import TaskResult, TaskTemplate, TaskType, TextChunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class BaseAIClient(ABC):
    """Abstract interface for LLM generation clients.

    All pipeline components depend on this interface, not on concrete
    implementations.  To add a new provider, subclass this and implement
    ``generate``.

    Example::

        class MyClient(BaseAIClient):
            async def generate(self, chunk, template) -> TaskResult:
                response = await my_sdk.complete(...)
                return TaskResult(...)
    """

    @abstractmethod
    async def generate(
        self,
        chunk: TextChunk,
        template: TaskTemplate,
    ) -> TaskResult:
        """Generate a task result for one chunk using the given template.

        Args:
            chunk:    Source ``TextChunk`` providing the generation context.
            template: ``TaskTemplate`` with system/user prompts and parameters.

        Returns:
            A validated ``TaskResult`` with raw and parsed outputs.

        Raises:
            ProcessingError: On unrecoverable generation failure.
        """
        ...


# ---------------------------------------------------------------------------
# Mock client (deterministic stub)
# ---------------------------------------------------------------------------


class MockAIClient(BaseAIClient):
    """Deterministic offline stub — no API key or network required.

    Constructs plausible outputs from the first N words of the chunk text.
    Output structure mirrors what a real LLM would return, including a
    ``parsed_output`` dict, so downstream code works identically.

    Attributes:
        MODEL_NAME: Identifier written into every ``TaskResult``.

    Example::

        client = MockAIClient()
        result = await client.generate(chunk, template)
        print(result.model_name)  # "mock-llm-v1"
    """

    MODEL_NAME: str = "mock-llm-v1"

    _TEMPLATES: Dict[str, str] = {
        TaskType.QA_GENERATION: (
            "Q: What does the following passage primarily discuss?\n"
            "A: The passage discusses: {summary}"
        ),
        TaskType.SUMMARIZATION: "Summary: {summary}",
        TaskType.INSTRUCTION_FOLLOWING: (
            "Instruction: Explain the key point concisely.\n"
            "Response: {summary}"
        ),
        TaskType.CLASSIFICATION: (
            "Category: Informational\nConfidence: 0.87\nEvidence: {summary}"
        ),
        TaskType.CHAIN_OF_THOUGHT: (
            "Step 1: Identify the subject.\nStep 2: Extract key claims.\n"
            "Step 3: Synthesise.\nConclusion: {summary}"
        ),
        TaskType.DIALOGUE: (
            "User: Can you tell me more about this topic?\n"
            "Assistant: Certainly! {summary}"
        ),
    }

    def _derive_summary(self, text: str, max_words: int = 25) -> str:
        words = text.split()
        snippet = words[:max_words]
        suffix = "..." if len(words) > max_words else "."
        return " ".join(snippet) + suffix

    async def generate(self, chunk: TextChunk, template: TaskTemplate) -> TaskResult:
        start = time.monotonic()
        await asyncio.sleep(0.005)  # Simulate minimal latency

        summary = self._derive_summary(chunk.text)
        task_type_value: str = (
            template.task_type
            if isinstance(template.task_type, str)
            else template.task_type.value
        )
        output_template = self._TEMPLATES.get(
            task_type_value,
            self._TEMPLATES[TaskType.SUMMARIZATION],
        )
        raw_output = output_template.format(summary=summary)
        latency_ms = round((time.monotonic() - start) * 1_000, 3)

        return TaskResult(
            chunk_id=chunk.id,
            task_type=template.task_type,
            raw_output=raw_output,
            parsed_output={"text": raw_output},
            generation_latency_ms=latency_ms,
            model_name=self.MODEL_NAME,
            prompt_tokens=chunk.tokens,
            completion_tokens=len(raw_output.split()),
        )


# ---------------------------------------------------------------------------
# LiteLLM client (real multi-provider)
# ---------------------------------------------------------------------------


class LiteLLMAIClient(BaseAIClient):
    """Production LLM client via ``litellm`` supporting 100+ providers.

    Handles async request dispatch, configurable timeouts, exponential-
    backoff retries, and structured JSON response parsing.  Falls back to
    raw text storage when the model does not return valid JSON.

    Supported model strings (examples)::

        "openai/gpt-4o-mini"          # OpenAI (needs OPENAI_API_KEY)
        "anthropic/claude-3-haiku"    # Anthropic (needs ANTHROPIC_API_KEY)
        "gemini/gemini-1.5-flash"     # Google (needs GEMINI_API_KEY)
        "ollama/mistral"              # Local Ollama (no key needed)
        "azure/gpt-4o"                # Azure OpenAI

    Args:
        model:       LiteLLM model string (default ``"openai/gpt-4o-mini"``).
        timeout:     Per-request timeout in seconds (default 30.0).
        max_retries: Maximum retry attempts on transient failure (default 3).
        temperature: Sampling temperature override (default: use template value).

    Example::

        import os
        os.environ["OPENAI_API_KEY"] = "sk-..."
        client = LiteLLMAIClient(model="openai/gpt-4o-mini")
        result = await client.generate(chunk, template)
    """

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        timeout: float = 30.0,
        max_retries: int = 3,
        temperature: Optional[float] = None,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._temperature_override = temperature
        self._validate_litellm()

    @staticmethod
    def _validate_litellm() -> None:
        """Raise ImportError early if litellm is not installed."""
        try:
            import litellm  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "litellm is required for LiteLLMAIClient. "
                "Install it with: pip install litellm"
            ) from exc

    def _build_messages(self, chunk: TextChunk, template: TaskTemplate) -> list:
        """Construct the messages list for the LiteLLM call.

        Args:
            chunk:    Source text chunk.
            template: Task template with system/user prompts.

        Returns:
            OpenAI-compatible messages list.
        """
        user_content = template.user_prompt_template.format(text=chunk.text)
        return [
            {"role": "system", "content": template.system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _parse_response(content: str) -> Optional[Dict[str, Any]]:
        """Attempt to parse the LLM response as JSON.

        Args:
            content: Raw string output from the LLM.

        Returns:
            Parsed dict if content is valid JSON, else ``None``.
        """
        try:
            # Handle markdown code fences: ```json ... ```
            stripped = content.strip()
            if stripped.startswith("```"):
                lines = stripped.split("\n")
                stripped = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return None

    async def _call_with_retry(
        self,
        messages: list,
        template: TaskTemplate,
    ) -> tuple[str, float]:
        """Invoke litellm with exponential-backoff retries.

        Args:
            messages: OpenAI-format message list.
            template: Task template (for max_tokens and temperature).

        Returns:
            Tuple of ``(response_content, latency_ms)``.

        Raises:
            ProcessingError: After ``max_retries`` failures.
        """
        import litellm

        temperature = (
            self._temperature_override
            if self._temperature_override is not None
            else template.temperature
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                start = time.monotonic()
                response = await asyncio.wait_for(
                    litellm.acompletion(
                        model=self.model,
                        messages=messages,
                        max_tokens=template.max_tokens,
                        temperature=temperature,
                    ),
                    timeout=self.timeout,
                )
                latency_ms = round((time.monotonic() - start) * 1_000, 3)
                content: str = response.choices[0].message.content or ""
                return content, latency_ms

            except asyncio.TimeoutError as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "LiteLLMAIClient: timeout on attempt %d/%d (model=%s); "
                    "retrying in %ds.",
                    attempt + 1, self.max_retries, self.model, wait,
                )
                await asyncio.sleep(wait)

            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "LiteLLMAIClient: error on attempt %d/%d: %s; retrying in %ds.",
                    attempt + 1, self.max_retries, exc, wait,
                )
                await asyncio.sleep(wait)

        raise ProcessingError(
            f"LiteLLMAIClient: all {self.max_retries} attempts failed "
            f"for model '{self.model}'. Last error: {last_exc}"
        )

    async def generate(self, chunk: TextChunk, template: TaskTemplate) -> TaskResult:
        """Call the configured LLM and return a validated ``TaskResult``.

        Args:
            chunk:    Source ``TextChunk`` providing the context.
            template: ``TaskTemplate`` selecting the task and prompts.

        Returns:
            A ``TaskResult`` with raw output, parsed JSON (if available),
            and accurate latency telemetry.

        Raises:
            ProcessingError: If all retry attempts are exhausted.
        """
        messages = self._build_messages(chunk, template)
        raw_output, latency_ms = await self._call_with_retry(messages, template)
        parsed_output = self._parse_response(raw_output)

        logger.debug(
            "LiteLLMAIClient: generated %d tokens in %.1fms (model=%s).",
            len(raw_output.split()), latency_ms, self.model,
        )

        return TaskResult(
            chunk_id=chunk.id,
            task_type=template.task_type,
            raw_output=raw_output,
            parsed_output=parsed_output,
            generation_latency_ms=latency_ms,
            model_name=self.model,
            prompt_tokens=chunk.tokens,
            completion_tokens=len(raw_output.split()),
        )
