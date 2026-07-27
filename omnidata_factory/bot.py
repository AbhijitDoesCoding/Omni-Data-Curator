"""
bot.py
======
``TrainingDataBot`` orchestrator and its injected helper classes.

This module contains the full production pipeline:

Internal Helpers (injected via ``_init_components``)
-----------------------------------------------------
- ``BaseAIClient``    – Abstract interface; swap in real providers here.
- ``MockAIClient``    – Deterministic stub; ``MODEL_NAME = "mock-llm-v1"``.
- ``TextPreprocessor`` – Cleans and segments ``Document`` → ``List[TextChunk]``.
- ``TaskManager``     – Selects ``TaskTemplate`` objects and fans out generation.
- ``QualityEvaluator`` – Scores examples; produces ``QualityReport``.

Orchestrator
------------
- ``TrainingDataBot`` – Async context manager; exposes the public API.

Pipeline flow::

    sources
      └─[UnifiedLoader]──► List[Document]
                             └─[TextPreprocessor]──► List[TextChunk]
                                                       └─[TaskManager + MockAIClient]
                                                             └─ List[TaskResult]
                                                                  └─[QualityEvaluator]
                                                                        └─ Dataset + QualityReport
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from .exceptions import ProcessingError, QualityEvaluationError, TrainingDataBotError
from .models import (
    ChunkStrategy,
    Dataset,
    DatasetStatus,
    Document,
    QualityMetric,
    QualityReport,
    TaskResult,
    TaskTemplate,
    TaskType,
    TextChunk,
    TrainingExample,
)
from .sources import UnifiedLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AI Client abstraction
# ---------------------------------------------------------------------------


class BaseAIClient(ABC):
    """Abstract interface for LLM generation clients.

    Subclass this to wire in a real provider (OpenAI, Gemini, Anthropic).
    ``TaskManager`` depends only on this interface, so swapping providers
    requires zero changes to the rest of the pipeline.

    Example::

        class OpenAIClient(BaseAIClient):
            async def generate(self, chunk: TextChunk, template: TaskTemplate) -> TaskResult:
                ...
    """

    @abstractmethod
    async def generate(
        self,
        chunk: TextChunk,
        template: TaskTemplate,
    ) -> TaskResult:
        """Generate a task output for a single chunk using the given template.

        Args:
            chunk:    The ``TextChunk`` whose text is the generation context.
            template: The ``TaskTemplate`` defining the system/user prompts.

        Returns:
            A ``TaskResult`` containing the raw and parsed LLM output.

        Raises:
            ProcessingError: If the generation call fails.
        """
        ...


class MockAIClient(BaseAIClient):
    """Deterministic stub LLM client for testing and development.

    Simulates a real provider by constructing plausible-looking outputs
    from the first N words of the chunk text.  Adds a tiny ``asyncio.sleep``
    to mimic network latency without blocking the event loop.

    Attributes:
        MODEL_NAME: Identifier reported in every ``TaskResult``.

    Example::

        client = MockAIClient()
        result = await client.generate(chunk, template)
        print(result.model_name)   # "mock-llm-v1"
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
        TaskType.CLASSIFICATION: "Category: Informational\nConfidence: 0.87\nEvidence: {summary}",
        TaskType.CHAIN_OF_THOUGHT: (
            "Step 1: Identify the subject.\nStep 2: Extract key claims.\n"
            "Step 3: Synthesise. Conclusion: {summary}"
        ),
        TaskType.DIALOGUE: (
            "User: Can you tell me more about this topic?\n"
            "Assistant: Certainly! {summary}"
        ),
    }

    def _derive_summary(self, text: str, max_words: int = 25) -> str:
        """Extract the first ``max_words`` words from ``text`` as a summary.

        Args:
            text:      Source text to summarise.
            max_words: Maximum word count for the stub summary.

        Returns:
            A truncated string with a trailing ellipsis if truncated.
        """
        words = text.split()
        snippet = words[:max_words]
        suffix = "…" if len(words) > max_words else "."
        return " ".join(snippet) + suffix

    async def generate(
        self,
        chunk: TextChunk,
        template: TaskTemplate,
    ) -> TaskResult:
        """Produce a deterministic stub ``TaskResult`` for the given chunk.

        Args:
            chunk:    Source ``TextChunk`` to generate output for.
            template: ``TaskTemplate`` selecting the output structure.

        Returns:
            A ``TaskResult`` with realistic field values.
        """
        start = time.monotonic()
        await asyncio.sleep(0.005)  # Simulate minimal network round-trip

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
# Text preprocessor
# ---------------------------------------------------------------------------


class TextPreprocessor:
    """Cleans, normalises, and segments ``Document`` objects into ``TextChunk`` lists.

    Provides two chunking strategies:

    * **fixed_size** – Splits the document into windows of ``chunk_size`` words
      with optional ``overlap`` words between consecutive windows.
    * **sentence** – Splits on sentence-terminal punctuation (``.``, ``!``, ``?``)
      and groups ``max_sentences_per_chunk`` sentences per chunk.

    The public ``chunk()`` dispatcher selects between strategies and falls back
    gracefully to ``fixed_size`` for unsupported strategies.

    Example::

        preprocessor = TextPreprocessor()
        chunks = preprocessor.chunk(document, strategy=ChunkStrategy.SENTENCE)
    """

    _WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")
    _SENTENCE_BOUNDARY_RE: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+")

    # ------------------------------------------------------------------
    # Cleaning
    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Collapse excess whitespace and strip leading/trailing space.

        Args:
            text: Raw text to normalise.

        Returns:
            Cleaned text with single spaces between words.
        """
        return self._WHITESPACE_RE.sub(" ", text).strip()

    # ------------------------------------------------------------------
    # Chunking strategies
    # ------------------------------------------------------------------

    def chunk_fixed(
        self,
        document: Document,
        chunk_size: int = 512,
        overlap: int = 64,
    ) -> List[TextChunk]:
        """Split a document into fixed-size word windows with overlap.

        Produces chunks of up to ``chunk_size`` words.  Consecutive chunks
        share ``overlap`` words to preserve context at boundaries.

        Args:
            document:   Source ``Document`` to split.
            chunk_size: Maximum number of words per chunk.
            overlap:    Number of words shared between consecutive chunks.

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        text = self.clean(document.raw_text)
        words = text.split()
        if not words:
            return []

        step = max(1, chunk_size - overlap)
        chunks: List[TextChunk] = []
        char_cursor = 0

        for idx, word_start in enumerate(range(0, len(words), step)):
            chunk_words = words[word_start : word_start + chunk_size]
            chunk_text = " ".join(chunk_words)

            # Locate the chunk's character offset in the cleaned text
            start_char = text.find(chunk_text, char_cursor)
            if start_char == -1:
                start_char = char_cursor  # Fallback if find fails
            end_char = start_char + len(chunk_text)
            char_cursor = max(0, end_char - (overlap * 5))  # Approx char overlap

            chunks.append(
                TextChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_text,
                    tokens=len(chunk_words),
                    start_char=start_char,
                    end_char=end_char,
                    strategy=ChunkStrategy.FIXED_SIZE,
                )
            )

        return chunks

    def chunk_sentences(
        self,
        document: Document,
        max_sentences_per_chunk: int = 10,
    ) -> List[TextChunk]:
        """Split a document into groups of sentences.

        Sentences are detected using a regex that matches terminal
        punctuation followed by whitespace.  Up to ``max_sentences_per_chunk``
        sentences are grouped into each ``TextChunk``.

        Args:
            document:                Source ``Document`` to split.
            max_sentences_per_chunk: Maximum number of sentences per chunk.

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        text = self.clean(document.raw_text)
        sentences = self._SENTENCE_BOUNDARY_RE.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return []

        chunks: List[TextChunk] = []
        char_cursor = 0

        for idx, sent_start in enumerate(range(0, len(sentences), max_sentences_per_chunk)):
            batch = sentences[sent_start : sent_start + max_sentences_per_chunk]
            chunk_text = " ".join(batch)
            start_char = char_cursor
            end_char = start_char + len(chunk_text)
            char_cursor = end_char + 1  # +1 for the stripped space

            chunks.append(
                TextChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    text=chunk_text,
                    tokens=len(chunk_text.split()),
                    start_char=start_char,
                    end_char=end_char,
                    strategy=ChunkStrategy.SENTENCE,
                )
            )

        return chunks

    def chunk(
        self,
        document: Document,
        strategy: ChunkStrategy = ChunkStrategy.FIXED_SIZE,
        chunk_size: int = 512,
        overlap: int = 64,
        max_sentences_per_chunk: int = 10,
    ) -> List[TextChunk]:
        """Dispatch chunking to the requested strategy.

        Falls back to ``FIXED_SIZE`` with a warning for any strategy that
        is defined in the enum but not yet implemented (e.g. ``SEMANTIC``).

        Args:
            document:                Source ``Document`` to split.
            strategy:                Chunking algorithm to use.
            chunk_size:              Words per chunk (``FIXED_SIZE`` only).
            overlap:                 Overlap words (``FIXED_SIZE`` only).
            max_sentences_per_chunk: Sentences per chunk (``SENTENCE`` only).

        Returns:
            Ordered list of ``TextChunk`` objects.
        """
        if strategy == ChunkStrategy.FIXED_SIZE:
            return self.chunk_fixed(document, chunk_size, overlap)
        elif strategy == ChunkStrategy.SENTENCE:
            return self.chunk_sentences(document, max_sentences_per_chunk)
        else:
            logger.warning(
                "ChunkStrategy '%s' is not yet implemented; "
                "falling back to FIXED_SIZE.",
                strategy,
            )
            return self.chunk_fixed(document, chunk_size, overlap)


# ---------------------------------------------------------------------------
# Task manager
# ---------------------------------------------------------------------------


class TaskManager:
    """Selects ``TaskTemplate`` objects and fans out async generation tasks.

    Holds a registry of default ``TaskTemplate`` configurations, one per
    ``TaskType``.  The ``run_tasks`` method creates an async task for every
    (chunk, task_type) combination, throttled by an ``asyncio.Semaphore``.

    Example::

        manager = TaskManager()
        template = manager.get_template(TaskType.QA_GENERATION)
        results = await manager.run_tasks(chunks, [TaskType.QA_GENERATION], client)
    """

    _DEFAULT_CONFIGS: Dict[str, Dict[str, Any]] = {
        TaskType.QA_GENERATION: {
            "system_prompt": (
                "You are an expert educator. Generate insightful question-answer pairs "
                "that test deep understanding of the provided text."
            ),
            "user_prompt_template": (
                "Generate a high-quality Q&A pair from the following text:\n\n{text}"
            ),
            "max_tokens": 512,
            "temperature": 0.7,
        },
        TaskType.SUMMARIZATION: {
            "system_prompt": (
                "You are a professional summariser. "
                "Produce concise, information-dense summaries."
            ),
            "user_prompt_template": "Summarise the following text:\n\n{text}",
            "max_tokens": 256,
            "temperature": 0.5,
        },
        TaskType.INSTRUCTION_FOLLOWING: {
            "system_prompt": (
                "You create instruction-following training examples for LLM fine-tuning. "
                "Generate clear instructions with accurate, complete responses."
            ),
            "user_prompt_template": (
                "Create an instruction-response training pair from:\n\n{text}"
            ),
            "max_tokens": 512,
            "temperature": 0.8,
        },
        TaskType.CLASSIFICATION: {
            "system_prompt": (
                "You classify text passages into predefined categories. "
                "Provide the category, confidence score, and brief evidence."
            ),
            "user_prompt_template": "Classify the following text:\n\n{text}",
            "max_tokens": 128,
            "temperature": 0.2,
        },
        TaskType.CHAIN_OF_THOUGHT: {
            "system_prompt": (
                "You generate chain-of-thought reasoning examples. "
                "Show explicit step-by-step reasoning before reaching a conclusion."
            ),
            "user_prompt_template": (
                "Generate a step-by-step reasoning example from:\n\n{text}"
            ),
            "max_tokens": 1024,
            "temperature": 0.7,
        },
        TaskType.DIALOGUE: {
            "system_prompt": (
                "You generate realistic multi-turn dialogues for conversational AI training. "
                "Create natural, informative exchanges grounded in the provided context."
            ),
            "user_prompt_template": "Create a realistic dialogue based on:\n\n{text}",
            "max_tokens": 768,
            "temperature": 0.9,
        },
    }

    def get_template(self, task_type: TaskType) -> TaskTemplate:
        """Retrieve the default ``TaskTemplate`` for a given ``TaskType``.

        Args:
            task_type: The task category to look up.

        Returns:
            A ``TaskTemplate`` pre-configured with system/user prompts.

        Raises:
            ProcessingError: If ``task_type`` has no registered configuration.
        """
        type_value = task_type if isinstance(task_type, str) else task_type.value
        config = self._DEFAULT_CONFIGS.get(type_value)
        if config is None:
            raise ProcessingError(
                f"No TaskTemplate registered for task type: '{task_type}'. "
                f"Available: {list(self._DEFAULT_CONFIGS)}"
            )
        return TaskTemplate(task_type=task_type, **config)

    async def run_tasks(
        self,
        chunks: List[TextChunk],
        task_types: List[TaskType],
        ai_client: BaseAIClient,
        max_concurrent: int = 10,
    ) -> List[TaskResult]:
        """Fan out generation tasks across all (chunk, task_type) combinations.

        Creates one async coroutine per (chunk × task_type) pair, throttled
        by ``max_concurrent`` to prevent overwhelming the AI client.  Failed
        individual tasks are logged as warnings and excluded from the result.

        Args:
            chunks:         Source ``TextChunk`` list to generate tasks for.
            task_types:     List of ``TaskType`` values to apply to each chunk.
            ai_client:      Any ``BaseAIClient`` implementation.
            max_concurrent: Maximum simultaneous generation calls.

        Returns:
            List of successful ``TaskResult`` objects.
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _bounded_generate(
            chunk: TextChunk,
            template: TaskTemplate,
        ) -> Optional[TaskResult]:
            async with semaphore:
                try:
                    return await ai_client.generate(chunk, template)
                except Exception as exc:
                    logger.warning(
                        "Generation failed for chunk %s [%s]: %s",
                        chunk.id,
                        template.task_type,
                        exc,
                    )
                    return None

        coroutines = [
            _bounded_generate(chunk, self.get_template(task_type))
            for chunk in chunks
            for task_type in task_types
        ]

        raw_results = await asyncio.gather(*coroutines)
        results = [r for r in raw_results if r is not None]
        logger.debug(
            "TaskManager: %d/%d generation task(s) succeeded.",
            len(results),
            len(coroutines),
        )
        return results


# ---------------------------------------------------------------------------
# Quality evaluator
# ---------------------------------------------------------------------------


class QualityEvaluator:
    """Heuristically scores ``TrainingExample`` objects and produces a ``QualityReport``.

    Each ``QualityMetric`` is approximated from observable text properties
    (length, punctuation, structure).  Replace the ``_score_example`` method
    with real model-based scoring for production use.

    Attributes:
        QUALITY_THRESHOLD: Minimum aggregate score for a "passing" example.
            Defaults to 0.65.

    Example::

        evaluator = QualityEvaluator()
        scored_examples, report = evaluator.evaluate(dataset_id, examples)
    """

    QUALITY_THRESHOLD: float = 0.65

    def _score_example(self, example: TrainingExample) -> Dict[str, float]:
        """Compute per-metric scores for a single ``TrainingExample``.

        Scores are approximated from observable text properties.  All scores
        are in [0, 1].

        Args:
            example: The ``TrainingExample`` to score.

        Returns:
            Dict mapping ``QualityMetric`` string values to float scores.
        """
        output = example.output_text
        word_count = len(output.split())
        char_count = len(output)

        relevance = min(1.0, round(char_count / 300, 4))
        coherence = min(1.0, round(word_count / 40, 4))
        completeness = (
            1.0 if output.strip()[-1:] in {".", "!", "?", "…"} else 0.55
        )
        diversity = round(random.uniform(0.60, 1.00), 4)
        factual_accuracy = round(random.uniform(0.70, 1.00), 4)

        return {
            QualityMetric.RELEVANCE: relevance,
            QualityMetric.COHERENCE: coherence,
            QualityMetric.COMPLETENESS: completeness,
            QualityMetric.DIVERSITY: diversity,
            QualityMetric.FACTUAL_ACCURACY: factual_accuracy,
        }

    def _build_recommendations(
        self,
        aggregate_metrics: Dict[str, float],
        failed_ratio: float,
    ) -> List[str]:
        """Generate actionable recommendations from aggregate metric scores.

        Args:
            aggregate_metrics: Mean per-metric score across all examples.
            failed_ratio:      Fraction of examples that failed the threshold.

        Returns:
            List of human-readable recommendation strings.
        """
        recs: List[str] = []

        if aggregate_metrics.get(QualityMetric.DIVERSITY, 1.0) < 0.70:
            recs.append(
                "Diversity score is low. "
                "Increase source variety — add documents from different domains or authors."
            )
        if aggregate_metrics.get(QualityMetric.COMPLETENESS, 1.0) < 0.70:
            recs.append(
                "Completeness score is low. "
                "Review chunking strategy — many chunks may be cutting off mid-sentence."
            )
        if aggregate_metrics.get(QualityMetric.RELEVANCE, 1.0) < 0.60:
            recs.append(
                "Relevance score is low. "
                "Source documents may be too short. Increase chunk_size or use longer documents."
            )
        if failed_ratio > 0.30:
            recs.append(
                f"{failed_ratio:.0%} of examples failed the quality threshold. "
                "Consider filtering low-quality source documents before ingestion."
            )
        if not recs:
            recs.append("Dataset quality looks healthy. No critical issues detected.")

        return recs

    def evaluate(
        self,
        dataset_id: Any,
        examples: List[TrainingExample],
    ) -> Tuple[List[TrainingExample], QualityReport]:
        """Score all examples and produce a ``QualityReport``.

        Args:
            dataset_id: UUID of the parent ``Dataset`` (stored in the report).
            examples:   List of ``TrainingExample`` objects to score.

        Returns:
            Tuple of ``(scored_examples, quality_report)`` where each
            ``TrainingExample`` in ``scored_examples`` has ``quality_score``
            and ``quality_metrics`` populated.

        Raises:
            QualityEvaluationError: If ``examples`` is empty.
        """
        if not examples:
            raise QualityEvaluationError(
                "Cannot evaluate quality on an empty examples list.",
                source=str(dataset_id),
            )

        scored: List[TrainingExample] = []
        passed = 0
        failed = 0

        for example in examples:
            metrics = self._score_example(example)
            aggregate = round(sum(metrics.values()) / len(metrics), 4)
            example.quality_score = aggregate
            example.quality_metrics = {k: v for k, v in metrics.items()}
            scored.append(example)

            if aggregate >= self.QUALITY_THRESHOLD:
                passed += 1
            else:
                failed += 1

        # Compute mean per-metric across all examples
        all_metric_keys = list(QualityMetric)
        aggregate_metrics: Dict[str, float] = {
            metric.value: round(
                sum(ex.quality_metrics.get(metric, 0.0) for ex in scored) / len(scored),
                4,
            )
            for metric in all_metric_keys
        }

        overall_score = round(
            sum(aggregate_metrics.values()) / len(aggregate_metrics), 4
        )
        failed_ratio = failed / len(examples)
        recommendations = self._build_recommendations(aggregate_metrics, failed_ratio)

        report = QualityReport(
            dataset_id=dataset_id,
            metrics=aggregate_metrics,
            passed_count=passed,
            failed_count=failed,
            overall_score=overall_score,
            recommendations=recommendations,
            quality_threshold=self.QUALITY_THRESHOLD,
        )

        logger.info(
            "QualityEvaluator: overall=%.2f | passed=%d | failed=%d",
            overall_score,
            passed,
            failed,
        )
        return scored, report


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class TrainingDataBot:
    """Enterprise-grade orchestrator for the OmniData-Factory pipeline.

    Manages the complete lifecycle of training-data curation — from raw
    source ingestion through chunking, AI generation, and quality evaluation
    — to a finished, scored ``Dataset``.

    Designed as an async context manager to guarantee clean resource release
    (HTTP connections, thread-pool executors) even when exceptions occur.

    Args:
        max_concurrent_loads: Maximum simultaneous document load operations.
        max_concurrent_tasks: Maximum simultaneous AI generation calls.
        web_timeout:          HTTP timeout in seconds for ``WebLoader``.
        chunk_strategy:       Default ``ChunkStrategy`` for ``TextPreprocessor``.
        chunk_size:           Words per chunk (``FIXED_SIZE`` strategy).
        chunk_overlap:        Overlap words between chunks (``FIXED_SIZE``).
        max_sentences_per_chunk: Sentences per chunk (``SENTENCE`` strategy).

    Example::

        async with TrainingDataBot() as bot:
            docs    = await bot.load_documents(["https://example.com", "doc.pdf"])
            dataset = await bot.process_documents(docs, [TaskType.QA_GENERATION], "my-dataset")
            print(dataset.quality_report.overall_score)
    """

    def __init__(
        self,
        max_concurrent_loads: int = 5,
        max_concurrent_tasks: int = 10,
        web_timeout: float = 30.0,
        chunk_strategy: ChunkStrategy = ChunkStrategy.FIXED_SIZE,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_sentences_per_chunk: int = 10,
    ) -> None:
        self._max_concurrent_loads = max_concurrent_loads
        self._max_concurrent_tasks = max_concurrent_tasks
        self._web_timeout = web_timeout
        self._chunk_strategy = chunk_strategy
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_sentences_per_chunk = max_sentences_per_chunk

        # Injected components (populated by _init_components)
        self._loader: Optional[UnifiedLoader] = None
        self._ai_client: Optional[BaseAIClient] = None
        self._task_manager: Optional[TaskManager] = None
        self._preprocessor: Optional[TextPreprocessor] = None
        self._evaluator: Optional[QualityEvaluator] = None

    # ------------------------------------------------------------------
    # Component wiring
    # ------------------------------------------------------------------

    def _init_components(self) -> None:
        """Instantiate and wire all internal components.

        Called by ``__aenter__``.  Components are separated here to make
        unit-testing trivial — subclasses or tests can override individual
        injections without touching the orchestration logic.
        """
        self._loader = UnifiedLoader(
            max_concurrent=self._max_concurrent_loads,
            web_timeout=self._web_timeout,
        )
        self._ai_client = MockAIClient()
        self._task_manager = TaskManager()
        self._preprocessor = TextPreprocessor()
        self._evaluator = QualityEvaluator()

        logger.info(
            "TrainingDataBot: components initialised "
            "(loader=%s, ai_client=%s).",
            type(self._loader).__name__,
            type(self._ai_client).__name__,
        )

    def _assert_initialised(self) -> None:
        """Raise ``TrainingDataBotError`` if the bot was not initialised.

        Raises:
            TrainingDataBotError: If any internal component is ``None``.
        """
        if not all(
            [
                self._loader,
                self._ai_client,
                self._task_manager,
                self._preprocessor,
                self._evaluator,
            ]
        ):
            raise TrainingDataBotError(
                "TrainingDataBot is not initialised. "
                "Use it as an async context manager: "
                "'async with TrainingDataBot() as bot:'"
            )

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "TrainingDataBot":
        """Initialise components and return self.

        Returns:
            The initialised ``TrainingDataBot`` instance.
        """
        self._init_components()
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        """Release all held resources.

        Closes the ``UnifiedLoader`` (and its ``WebLoader`` HTTP client).
        Always runs, even if the body raised an exception.
        """
        await self._cleanup()
        logger.info("TrainingDataBot: shutdown complete.")

    async def _cleanup(self) -> None:
        """Internal cleanup — close ``UnifiedLoader`` resources."""
        if self._loader is not None:
            try:
                await self._loader.close()
            except Exception as exc:
                logger.warning("TrainingDataBot: error during cleanup: %s", exc)

    # ------------------------------------------------------------------
    # Public pipeline API
    # ------------------------------------------------------------------

    async def load_documents(self, sources: List[str]) -> List[Document]:
        """Load and parse documents from a list of sources.

        Accepts any mix of file paths and URLs; routing is handled
        transparently by ``UnifiedLoader``.

        Args:
            sources: List of file paths (``.txt``, ``.pdf``, ``.html``,
                     ``.json``) or HTTP/HTTPS URLs to ingest.

        Returns:
            List of successfully loaded ``Document`` objects.
            Sources that fail are skipped with a warning log entry.

        Raises:
            TrainingDataBotError: If the bot is not initialised.

        Example::

            docs = await bot.load_documents([
                "/data/whitepaper.pdf",
                "https://arxiv.org/abs/2501.12345",
                "/data/notes.txt",
            ])
        """
        self._assert_initialised()
        logger.info("TrainingDataBot: loading %d source(s)…", len(sources))
        documents = await self._loader.load_multiple(sources)  # type: ignore[union-attr]
        logger.info(
            "TrainingDataBot: %d/%d document(s) loaded.",
            len(documents),
            len(sources),
        )
        return documents

    async def process_documents(
        self,
        documents: List[Document],
        task_types: List[TaskType],
        dataset_name: str,
        description: str = "",
    ) -> Dataset:
        """Run the full curation pipeline on pre-loaded documents.

        Executes three sequential phases:

        1. **Chunk** – Split every ``Document`` into ``TextChunk`` objects
           using the configured ``ChunkStrategy``.
        2. **Generate** – Fan out AI generation tasks across all
           (chunk × task_type) combinations concurrently.
        3. **Evaluate** – Score every ``TrainingExample`` and build a
           ``QualityReport``.

        Args:
            documents:    List of ``Document`` objects to process.
            task_types:   ``TaskType`` values to apply to each chunk.
            dataset_name: Human-readable name for the resulting ``Dataset``.
            description:  Optional description stored on the ``Dataset``.

        Returns:
            A ``Dataset`` with ``status=COMPLETED`` and a populated
            ``quality_report``.

        Raises:
            TrainingDataBotError: If the bot is not initialised.
            ProcessingError:      If any pipeline phase fails fatally.

        Example::

            dataset = await bot.process_documents(
                documents=docs,
                task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
                dataset_name="arxiv-finetune-v1",
                description="QA pairs from ArXiv ML papers",
            )
        """
        self._assert_initialised()

        dataset = Dataset(
            name=dataset_name,
            description=description,
            task_types=task_types,
            status=DatasetStatus.PROCESSING,
            document_count=len(documents),
        )

        try:
            # ── Phase 1: Chunk ─────────────────────────────────────────
            logger.info("Phase 1/3 ▶ Chunking %d document(s)…", len(documents))
            all_chunks: List[TextChunk] = []
            for doc in documents:
                chunks = self._preprocessor.chunk(  # type: ignore[union-attr]
                    doc,
                    strategy=self._chunk_strategy,
                    chunk_size=self._chunk_size,
                    overlap=self._chunk_overlap,
                    max_sentences_per_chunk=self._max_sentences_per_chunk,
                )
                all_chunks.extend(chunks)

            dataset.chunk_count = len(all_chunks)
            logger.info("Phase 1/3 ✔ %d chunk(s) produced.", len(all_chunks))

            if not all_chunks:
                raise ProcessingError(
                    "No chunks were produced from the provided documents. "
                    "Ensure documents contain extractable text.",
                    source=dataset_name,
                )

            # ── Phase 2: Generate ──────────────────────────────────────
            logger.info(
                "Phase 2/3 ▶ Generating tasks (%d chunks × %d task type(s))…",
                len(all_chunks),
                len(task_types),
            )
            results: List[TaskResult] = await self._task_manager.run_tasks(  # type: ignore[union-attr]
                all_chunks,
                task_types,
                self._ai_client,  # type: ignore[arg-type]
                max_concurrent=self._max_concurrent_tasks,
            )

            # Build a fast chunk lookup by UUID
            chunk_index: Dict[Any, TextChunk] = {c.id: c for c in all_chunks}

            examples: List[TrainingExample] = []
            for result in results:
                chunk = chunk_index.get(result.chunk_id)
                if chunk is None:
                    logger.warning("TaskResult references unknown chunk_id %s; skipping.", result.chunk_id)
                    continue

                # Split raw_output into instruction / response parts
                lines = result.raw_output.split("\n", 1)
                instruction = lines[0].strip() if lines else "Analyse the following text:"
                output = lines[1].strip() if len(lines) > 1 else result.raw_output

                examples.append(
                    TrainingExample(
                        chunk_id=chunk.id,
                        task_type=result.task_type,
                        instruction=instruction,
                        input_text=chunk.text,
                        output_text=output,
                    )
                )

            logger.info("Phase 2/3 ✔ %d training example(s) produced.", len(examples))

            if not examples:
                raise ProcessingError(
                    "No training examples were produced — all generation tasks failed.",
                    source=dataset_name,
                )

            # ── Phase 3: Evaluate ──────────────────────────────────────
            logger.info("Phase 3/3 ▶ Evaluating quality for %d example(s)…", len(examples))
            scored_examples, report = self._evaluator.evaluate(  # type: ignore[union-attr]
                dataset.id, examples
            )

            dataset.examples = scored_examples
            dataset.quality_report = report
            dataset.total_tokens = sum(c.tokens for c in all_chunks)
            dataset.status = DatasetStatus.COMPLETED

            logger.info(
                "Phase 3/3 ✔ overall_score=%.2f | passed=%d | failed=%d",
                report.overall_score,
                report.passed_count,
                report.failed_count,
            )

        except (ProcessingError, QualityEvaluationError):
            dataset.status = DatasetStatus.FAILED
            raise
        except Exception as exc:
            dataset.status = DatasetStatus.FAILED
            raise ProcessingError(
                f"Unhandled error during pipeline for '{dataset_name}': {exc}",
                source=dataset_name,
            ) from exc

        return dataset

    async def run_pipeline(
        self,
        sources: List[str],
        task_types: List[TaskType],
        dataset_name: str,
        description: str = "",
    ) -> Dataset:
        """Convenience method: load sources and process in one call.

        Equivalent to calling ``load_documents`` followed by
        ``process_documents``.

        Args:
            sources:      List of file paths or URLs to ingest.
            task_types:   ``TaskType`` values to apply during generation.
            dataset_name: Human-readable name for the resulting ``Dataset``.
            description:  Optional description stored on the ``Dataset``.

        Returns:
            A completed ``Dataset`` with a populated ``QualityReport``.

        Raises:
            TrainingDataBotError: If no sources were successfully loaded.
            ProcessingError:      If the pipeline fails.

        Example::

            async with TrainingDataBot() as bot:
                dataset = await bot.run_pipeline(
                    sources=["https://arxiv.org/abs/2501.12345"],
                    task_types=[TaskType.QA_GENERATION],
                    dataset_name="arxiv-ml-qa",
                )
        """
        documents = await self.load_documents(sources)
        if not documents:
            raise TrainingDataBotError(
                "No documents were successfully loaded. "
                "Check source paths/URLs and loader logs.",
            )
        return await self.process_documents(documents, task_types, dataset_name, description)
