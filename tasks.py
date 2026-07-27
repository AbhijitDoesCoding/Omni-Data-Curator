"""
tasks.py
========
Task generators and orchestrator for the OmniData-Factory pipeline.

Each generator produces ``TaskResult`` objects via structured LLM prompts.
The ``TaskManager`` dispatches chunk × task_type pairs concurrently using
``asyncio.Semaphore`` for back-pressure.

Generators
----------
QAGenerator            – Synthetic question-answer pairs
SummarizationGenerator – Multi-level abstractive summaries
ClassificationGenerator – Category labels, confidence scores, and tags

Orchestrator
------------
TaskManager – Holds templates, selects generator, fans out async tasks
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ai import BaseAIClient
from exceptions import ProcessingError
from models import TaskResult, TaskTemplate, TaskType, TextChunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base generator
# ---------------------------------------------------------------------------


class BaseTaskGenerator(ABC):
    """Abstract base for all task generators.

    Subclasses implement ``task_type`` and ``build_template`` to define the
    prompt structure for their task, then call the AI client to generate.
    """

    @property
    @abstractmethod
    def task_type(self) -> TaskType:
        """The ``TaskType`` this generator handles."""
        ...

    @abstractmethod
    def build_template(self) -> TaskTemplate:
        """Construct the ``TaskTemplate`` for this generator.

        Returns:
            A fully configured ``TaskTemplate`` ready for ``ai_client.generate``.
        """
        ...

    async def generate(
        self,
        chunk: TextChunk,
        ai_client: BaseAIClient,
    ) -> TaskResult:
        """Generate a ``TaskResult`` for the given chunk.

        Args:
            chunk:     Source ``TextChunk`` to process.
            ai_client: Configured ``BaseAIClient`` implementation.

        Returns:
            A ``TaskResult`` validated by Pydantic.

        Raises:
            ProcessingError: On generation failure.
        """
        template = self.build_template()
        return await ai_client.generate(chunk, template)


# ---------------------------------------------------------------------------
# Concrete generators
# ---------------------------------------------------------------------------


class QAGenerator(BaseTaskGenerator):
    """Generates synthetic question-answer training pairs.

    Prompts the LLM to produce a JSON object with ``question`` and
    ``answer`` fields from the source chunk text.

    Output JSON schema::

        {
            "question": "What is the main topic?",
            "answer": "The main topic is..."
        }

    Example::

        gen = QAGenerator()
        result = await gen.generate(chunk, ai_client)
        qa = result.parsed_output  # {"question": ..., "answer": ...}
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.QA_GENERATION

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You are an expert educator creating high-quality Q&A pairs for "
                "LLM fine-tuning. Generate a single question-answer pair that tests "
                "deep understanding of the provided text. "
                "Respond ONLY with valid JSON in this exact format: "
                '{\"question\": \"...\", \"answer\": \"...\"}'
            ),
            user_prompt_template=(
                "Generate a question-answer pair from the following text:\n\n{text}"
            ),
            output_schema={"question": "string", "answer": "string"},
            max_tokens=512,
            temperature=0.7,
        )


class SummarizationGenerator(BaseTaskGenerator):
    """Generates abstractive summaries with key bullet points.

    Prompts the LLM to produce a JSON object with ``summary`` and
    ``key_points`` fields.

    Output JSON schema::

        {
            "summary": "One-paragraph summary...",
            "key_points": ["Point 1", "Point 2", "Point 3"]
        }

    Example::

        gen = SummarizationGenerator()
        result = await gen.generate(chunk, ai_client)
        data = result.parsed_output  # {"summary": ..., "key_points": [...]}
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.SUMMARIZATION

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You are a professional content summariser. "
                "Produce concise, information-dense summaries that capture all "
                "key ideas. Respond ONLY with valid JSON in this exact format: "
                '{\"summary\": \"...\", \"key_points\": [\"...\", \"...\"]}'
            ),
            user_prompt_template=(
                "Summarise the following text:\n\n{text}"
            ),
            output_schema={
                "summary": "string",
                "key_points": "list[string]",
            },
            max_tokens=400,
            temperature=0.5,
        )


class ClassificationGenerator(BaseTaskGenerator):
    """Extracts category labels, confidence scores, and entity tags.

    Prompts the LLM to classify the text and return structured metadata.

    Output JSON schema::

        {
            "category": "Technology",
            "confidence": 0.92,
            "tags": ["AI", "machine learning", "NLP"]
        }

    Example::

        gen = ClassificationGenerator()
        result = await gen.generate(chunk, ai_client)
        data = result.parsed_output  # {"category": ..., "confidence": ..., "tags": [...]}
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.CLASSIFICATION

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You are a text classification expert. Classify the provided text "
                "into the most appropriate category and extract relevant tags. "
                "Respond ONLY with valid JSON in this exact format: "
                '{\"category\": \"...\", \"confidence\": 0.95, \"tags\": [\"...\"]}'
            ),
            user_prompt_template=(
                "Classify the following text and extract tags:\n\n{text}"
            ),
            output_schema={
                "category": "string",
                "confidence": "float[0,1]",
                "tags": "list[string]",
            },
            max_tokens=200,
            temperature=0.2,
        )


class InstructionFollowingGenerator(BaseTaskGenerator):
    """Generates instruction-response training pairs.

    Output JSON schema::

        {
            "instruction": "Explain...",
            "response": "..."
        }
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.INSTRUCTION_FOLLOWING

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You create instruction-following training examples for LLM fine-tuning. "
                "Generate a clear instruction and a complete, accurate response. "
                "Respond ONLY with valid JSON: "
                '{\"instruction\": \"...\", \"response\": \"...\"}'
            ),
            user_prompt_template=(
                "Create an instruction-response training pair from:\n\n{text}"
            ),
            output_schema={"instruction": "string", "response": "string"},
            max_tokens=600,
            temperature=0.8,
        )


class ChainOfThoughtGenerator(BaseTaskGenerator):
    """Generates step-by-step reasoning examples.

    Output JSON schema::

        {
            "question": "...",
            "reasoning_steps": ["Step 1: ...", "Step 2: ..."],
            "conclusion": "..."
        }
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.CHAIN_OF_THOUGHT

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You generate chain-of-thought reasoning examples for LLM training. "
                "Show explicit, numbered reasoning steps before reaching a conclusion. "
                "Respond ONLY with valid JSON: "
                '{\"question\": \"...\", \"reasoning_steps\": [\"...\"], \"conclusion\": \"...\"}'
            ),
            user_prompt_template=(
                "Generate a chain-of-thought reasoning example from:\n\n{text}"
            ),
            output_schema={
                "question": "string",
                "reasoning_steps": "list[string]",
                "conclusion": "string",
            },
            max_tokens=800,
            temperature=0.7,
        )


class DialogueGenerator(BaseTaskGenerator):
    """Generates multi-turn conversational dialogue examples.

    Output JSON schema::

        {
            "turns": [
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }
    """

    @property
    def task_type(self) -> TaskType:
        return TaskType.DIALOGUE

    def build_template(self) -> TaskTemplate:
        return TaskTemplate(
            task_type=self.task_type,
            system_prompt=(
                "You generate realistic multi-turn conversational dialogues for "
                "conversational AI training. Create 2-4 turns grounded in the context. "
                "Respond ONLY with valid JSON: "
                '{\"turns\": [{\"role\": \"user\", \"content\": \"...\"}, '
                '{\"role\": \"assistant\", \"content\": \"...\"}]}'
            ),
            user_prompt_template=(
                "Create a realistic dialogue based on:\n\n{text}"
            ),
            output_schema={
                "turns": "list[{role: string, content: string}]",
            },
            max_tokens=700,
            temperature=0.9,
        )


# ---------------------------------------------------------------------------
# Task manager (orchestrator)
# ---------------------------------------------------------------------------


class TaskManager:
    """Selects generators by ``TaskType`` and fans out async generation tasks.

    Maintains a registry of ``BaseTaskGenerator`` instances keyed by
    ``TaskType``.  The ``run_tasks`` method creates coroutines for every
    (chunk × task_type) pair, throttled by an ``asyncio.Semaphore``.

    Example::

        manager = TaskManager()
        results = await manager.run_tasks(
            chunks, [TaskType.QA_GENERATION, TaskType.SUMMARIZATION], client
        )
    """

    def __init__(self) -> None:
        self._generators: Dict[str, BaseTaskGenerator] = {
            TaskType.QA_GENERATION: QAGenerator(),
            TaskType.SUMMARIZATION: SummarizationGenerator(),
            TaskType.CLASSIFICATION: ClassificationGenerator(),
            TaskType.INSTRUCTION_FOLLOWING: InstructionFollowingGenerator(),
            TaskType.CHAIN_OF_THOUGHT: ChainOfThoughtGenerator(),
            TaskType.DIALOGUE: DialogueGenerator(),
        }

    def get_generator(self, task_type: TaskType) -> BaseTaskGenerator:
        """Retrieve the generator for a given ``TaskType``.

        Args:
            task_type: The task category to look up.

        Returns:
            The matching ``BaseTaskGenerator`` instance.

        Raises:
            ProcessingError: If no generator is registered for ``task_type``.
        """
        type_value = task_type if isinstance(task_type, str) else task_type.value
        gen = self._generators.get(type_value)
        if gen is None:
            raise ProcessingError(
                f"No generator registered for TaskType '{task_type}'. "
                f"Available: {list(self._generators)}"
            )
        return gen

    def get_template(self, task_type: TaskType) -> TaskTemplate:
        """Convenience: retrieve the ``TaskTemplate`` for a given type.

        Args:
            task_type: The task category.

        Returns:
            ``TaskTemplate`` from the matching generator.
        """
        return self.get_generator(task_type).build_template()

    async def run_tasks(
        self,
        chunks: List[TextChunk],
        task_types: List[TaskType],
        ai_client: BaseAIClient,
        max_concurrent: int = 10,
        progress_callback: Optional[Any] = None,
    ) -> List[TaskResult]:
        """Fan out generation tasks across all (chunk × task_type) pairs.

        Uses ``asyncio.Semaphore`` to cap concurrent LLM calls.  Failed
        individual tasks are logged and excluded from the result rather than
        aborting the entire batch.

        Args:
            chunks:            Source ``TextChunk`` list.
            task_types:        ``TaskType`` values to apply to each chunk.
            ai_client:         Any ``BaseAIClient`` implementation.
            max_concurrent:    Maximum simultaneous generation calls (default 10).
            progress_callback: Optional async callable ``(completed, total)`` for
                               progress reporting.

        Returns:
            List of successful ``TaskResult`` objects.
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        total = len(chunks) * len(task_types)
        completed_count = 0

        async def _bounded_generate(
            chunk: TextChunk,
            task_type: TaskType,
        ) -> Optional[TaskResult]:
            nonlocal completed_count
            async with semaphore:
                try:
                    generator = self.get_generator(task_type)
                    result = await generator.generate(chunk, ai_client)
                    completed_count += 1
                    if progress_callback is not None:
                        await progress_callback(completed_count, total)
                    return result
                except Exception as exc:
                    logger.warning(
                        "TaskManager: generation failed for chunk %s [%s]: %s",
                        chunk.id,
                        task_type,
                        exc,
                    )
                    completed_count += 1
                    return None

        coroutines = [
            _bounded_generate(chunk, task_type)
            for chunk in chunks
            for task_type in task_types
        ]

        raw_results = await asyncio.gather(*coroutines)
        results = [r for r in raw_results if r is not None]

        logger.info(
            "TaskManager: %d/%d task(s) succeeded.",
            len(results),
            total,
        )
        return results
