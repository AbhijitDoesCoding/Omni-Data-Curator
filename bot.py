"""
bot.py
======
``TrainingDataBot`` — central orchestrator of the OmniData-Factory pipeline.

Pipeline flow::

    sources
      └─[UnifiedLoader]──► List[Document]
                             └─[TextPreprocessor]──► List[TextChunk]
                                                       └─[TaskManager + AIClient]
                                                             └─ List[TaskResult]
                                                                  └─[QualityEvaluator]
                                                                        └─ Dataset + QualityReport
                                                                               └─[DatasetExporter]
                                                                                     └─ JSONL / CSV

Phase 2 additions
-----------------
- Imports engine helpers from dedicated modules (preprocessing, ai, tasks, evaluation, storage)
- ``evaluate_dataset`` — re-run quality evaluation on any Dataset
- ``export_dataset``   — export a Dataset to JSONL / CSV (with optional splits)
- ``quick_process``    — one-liner: load → process → evaluate → export
- ``get_statistics``   — session-level stats: counts, averages, job summary
- Internal job registry (``_jobs``) and dataset registry (``_datasets``)
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai import BaseAIClient, LiteLLMAIClient, MockAIClient
from evaluation import QualityEvaluator
from exceptions import ProcessingError, QualityEvaluationError, TrainingDataBotError
from models import (
    ChunkStrategy,
    Dataset,
    DatasetStatus,
    ExportFormat,
    JobStatus,
    ProcessingJob,
    QualityReport,
    TaskResult,
    TaskType,
    TextChunk,
    TrainingExample,
)
from preprocessing import TextPreprocessor
from sources import UnifiedLoader
from storage import DatasetExporter
from tasks import TaskManager

logger = logging.getLogger(__name__)


class TrainingDataBot:
    """Enterprise-grade orchestrator for the OmniData-Factory curation pipeline.

    Manages the full lifecycle — from source ingestion through chunking, AI
    generation, quality evaluation, and structured export — behind a clean,
    fully-async public API.

    All engine components are injected via ``_init_components``, making every
    subsystem swappable without changing pipeline logic.

    Args:
        max_concurrent_loads:    Max simultaneous document load operations.
        max_concurrent_tasks:    Max simultaneous AI generation calls.
        web_timeout:             HTTP timeout (seconds) for ``WebLoader``.
        chunk_strategy:          Default ``ChunkStrategy``.
        chunk_size:              Words per chunk (FIXED_SIZE strategy).
        chunk_overlap:           Overlap words (FIXED_SIZE strategy).
        max_sentences_per_chunk: Sentences per chunk (SENTENCE strategy).
        max_paragraphs_per_chunk:Paragraphs per chunk (PARAGRAPH strategy).
        ai_model:                LiteLLM model string, or ``"mock"`` for the
                                 offline stub (default).
        quality_threshold:       Minimum quality score to pass evaluation.

    Example::

        async with TrainingDataBot() as bot:
            dataset = await bot.run_pipeline(
                sources=["doc.pdf", "https://arxiv.org/abs/2501.12345"],
                task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
                dataset_name="arxiv-qa-v1",
            )
            paths = await bot.export_dataset(dataset, "./output/", split=True)
            print(paths)

    One-liner::

        async with TrainingDataBot() as bot:
            paths = await bot.quick_process(
                source="whitepaper.pdf",
                output_path="./out",
                task_types=[TaskType.QA_GENERATION],
                split=True,
            )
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
        max_paragraphs_per_chunk: int = 5,
        ai_model: str = "mock",
        quality_threshold: float = 0.65,
    ) -> None:
        self._max_concurrent_loads = max_concurrent_loads
        self._max_concurrent_tasks = max_concurrent_tasks
        self._web_timeout = web_timeout
        self._chunk_strategy = chunk_strategy
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_sentences_per_chunk = max_sentences_per_chunk
        self._max_paragraphs_per_chunk = max_paragraphs_per_chunk
        self._ai_model = ai_model
        self._quality_threshold = quality_threshold

        # Injected components (populated by _init_components)
        self._loader: Optional[UnifiedLoader] = None
        self._ai_client: Optional[BaseAIClient] = None
        self._task_manager: Optional[TaskManager] = None
        self._preprocessor: Optional[TextPreprocessor] = None
        self._evaluator: Optional[QualityEvaluator] = None
        self._exporter: Optional[DatasetExporter] = None

        # Session state registries
        self._jobs: Dict[str, ProcessingJob] = {}
        self._datasets: Dict[str, Dataset] = {}

    # ------------------------------------------------------------------
    # Component wiring
    # ------------------------------------------------------------------

    def _init_components(self) -> None:
        """Instantiate and wire all engine components.

        Called by ``__aenter__``.  Override in a subclass to inject mocks
        or alternative implementations for testing.
        """
        self._loader = UnifiedLoader(
            max_concurrent=self._max_concurrent_loads,
            web_timeout=self._web_timeout,
        )

        if self._ai_model == "mock":
            self._ai_client = MockAIClient()
        else:
            self._ai_client = LiteLLMAIClient(
                model=self._ai_model,
                max_retries=3,
            )

        self._task_manager = TaskManager()
        self._preprocessor = TextPreprocessor()
        self._evaluator = QualityEvaluator(quality_threshold=self._quality_threshold)
        self._exporter = DatasetExporter()

        logger.info(
            "TrainingDataBot: components initialised "
            "(loader=%s, ai_client=%s, chunk_strategy=%s).",
            type(self._loader).__name__,
            type(self._ai_client).__name__,
            self._chunk_strategy,
        )

    def _assert_initialised(self) -> None:
        """Raise ``TrainingDataBotError`` if the bot was not initialised via context manager."""
        required = [
            self._loader, self._ai_client, self._task_manager,
            self._preprocessor, self._evaluator, self._exporter,
        ]
        if not all(required):
            raise TrainingDataBotError(
                "TrainingDataBot is not initialised. "
                "Use it as an async context manager: "
                "'async with TrainingDataBot() as bot:'"
            )

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "TrainingDataBot":
        self._init_components()
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        await self._cleanup()
        logger.info("TrainingDataBot: shutdown complete.")

    async def _cleanup(self) -> None:
        if self._loader is not None:
            try:
                await self._loader.close()
            except Exception as exc:
                logger.warning("TrainingDataBot: error during cleanup: %s", exc)

    # ------------------------------------------------------------------
    # Core pipeline methods
    # ------------------------------------------------------------------

    async def load_documents(self, sources: List[str]):
        """Load and parse documents from a list of file paths or URLs.

        Args:
            sources: Paths (.pdf, .txt, .html, .json) or HTTP(S) URLs.

        Returns:
            List of successfully loaded ``Document`` objects.
        """
        self._assert_initialised()
        logger.info("TrainingDataBot: loading %d source(s)...", len(sources))
        documents = await self._loader.load_multiple(sources)  # type: ignore[union-attr]
        logger.info("TrainingDataBot: %d/%d document(s) loaded.", len(documents), len(sources))
        return documents

    async def process_documents(
        self,
        documents,
        task_types: List[TaskType],
        dataset_name: str,
        description: str = "",
    ) -> Dataset:
        """Run the 3-phase curation pipeline on pre-loaded documents.

        Phase 1: Chunk → Phase 2: Generate → Phase 3: Evaluate

        Args:
            documents:    Pre-loaded ``Document`` list.
            task_types:   ``TaskType`` values to apply to each chunk.
            dataset_name: Human-readable name for the ``Dataset``.
            description:  Optional dataset description.

        Returns:
            A completed ``Dataset`` with a populated ``QualityReport``.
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
            logger.info("Phase 1/3 Chunking %d document(s)...", len(documents))
            all_chunks: List[TextChunk] = []
            for doc in documents:
                chunks = self._preprocessor.chunk(  # type: ignore[union-attr]
                    doc,
                    strategy=self._chunk_strategy,
                    chunk_size=self._chunk_size,
                    overlap=self._chunk_overlap,
                    max_sentences_per_chunk=self._max_sentences_per_chunk,
                    max_paragraphs_per_chunk=self._max_paragraphs_per_chunk,
                )
                all_chunks.extend(chunks)

            dataset.chunk_count = len(all_chunks)
            logger.info("Phase 1/3 Done: %d chunk(s) produced.", len(all_chunks))

            if not all_chunks:
                raise ProcessingError(
                    "No chunks were produced — ensure documents contain text.",
                    source=dataset_name,
                )

            # ── Phase 2: Generate ──────────────────────────────────────
            logger.info(
                "Phase 2/3 Generating tasks (%d chunks x %d task type(s))...",
                len(all_chunks), len(task_types),
            )
            results: List[TaskResult] = await self._task_manager.run_tasks(  # type: ignore[union-attr]
                all_chunks,
                task_types,
                self._ai_client,  # type: ignore[arg-type]
                max_concurrent=self._max_concurrent_tasks,
            )

            chunk_index: Dict[Any, TextChunk] = {c.id: c for c in all_chunks}
            examples: List[TrainingExample] = []

            for result in results:
                chunk = chunk_index.get(result.chunk_id)
                if chunk is None:
                    logger.warning("TaskResult references unknown chunk_id %s; skipping.", result.chunk_id)
                    continue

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

            logger.info("Phase 2/3 Done: %d training example(s) produced.", len(examples))

            if not examples:
                raise ProcessingError(
                    "No training examples produced — all generation tasks failed.",
                    source=dataset_name,
                )

            # ── Phase 3: Evaluate ──────────────────────────────────────
            logger.info("Phase 3/3 Evaluating quality for %d example(s)...", len(examples))
            scored_examples, report = self._evaluator.evaluate(  # type: ignore[union-attr]
                dataset.id, examples
            )

            dataset.examples = scored_examples
            dataset.quality_report = report
            dataset.total_tokens = sum(c.tokens for c in all_chunks)
            dataset.status = DatasetStatus.COMPLETED

            logger.info(
                "Phase 3/3 Done: overall_score=%.4f | passed=%d | failed=%d",
                report.overall_score, report.passed_count, report.failed_count,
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

        self._datasets[str(dataset.id)] = dataset
        return dataset

    async def run_pipeline(
        self,
        sources: List[str],
        task_types: List[TaskType],
        dataset_name: str,
        description: str = "",
    ) -> Dataset:
        """One-call load + process pipeline.

        Args:
            sources:      File paths or URLs to ingest.
            task_types:   ``TaskType`` values for generation.
            dataset_name: Name for the resulting ``Dataset``.
            description:  Optional description.

        Returns:
            Completed ``Dataset``.
        """
        documents = await self.load_documents(sources)
        if not documents:
            raise TrainingDataBotError(
                "No documents loaded. Check source paths/URLs and loader logs."
            )
        return await self.process_documents(documents, task_types, dataset_name, description)

    # ------------------------------------------------------------------
    # New Phase 2 superpowers
    # ------------------------------------------------------------------

    async def evaluate_dataset(self, dataset: Dataset) -> Tuple[Dataset, QualityReport]:
        """Re-run quality evaluation on any existing ``Dataset``.

        Useful for re-evaluating with updated thresholds or metrics without
        re-running the expensive generation phase.

        Args:
            dataset: A ``Dataset`` with at least one ``TrainingExample``.

        Returns:
            Tuple of ``(updated_dataset, quality_report)``.

        Raises:
            QualityEvaluationError: If ``dataset.examples`` is empty.
        """
        self._assert_initialised()
        scored, report = self._evaluator.evaluate(  # type: ignore[union-attr]
            dataset.id, dataset.examples
        )
        dataset.examples = scored
        dataset.quality_report = report
        logger.info(
            "TrainingDataBot.evaluate_dataset: re-evaluated %d examples | score=%.4f",
            len(scored), report.overall_score,
        )
        return dataset, report

    async def export_dataset(
        self,
        dataset: Dataset,
        output_path: str | Path,
        fmt: ExportFormat = ExportFormat.JSONL,
        split: bool = False,
        split_ratios: tuple = (0.8, 0.1, 0.1),
        quality_filter: Optional[float] = None,
    ) -> Dict[str, Path]:
        """Export a ``Dataset`` to disk.

        Args:
            dataset:        ``Dataset`` to export.
            output_path:    File path (single export) or directory (splits).
            fmt:            ``ExportFormat.JSONL`` or ``ExportFormat.CSV``.
            split:          If True, export train / val / test splits.
            split_ratios:   ``(train, val, test)`` fractions (default 80/10/10).
            quality_filter: Only export examples at or above this score.

        Returns:
            Dict ``{"file": Path}`` for single export, or
            ``{"train": Path, "val": Path, "test": Path}`` for splits.
        """
        self._assert_initialised()
        if split:
            paths = self._exporter.export_splits(  # type: ignore[union-attr]
                dataset, output_path, fmt, split_ratios, quality_filter=quality_filter
            )
            logger.info("TrainingDataBot.export_dataset: splits written to '%s'.", output_path)
            return paths
        else:
            path = self._exporter.export(dataset, output_path, fmt, quality_filter)  # type: ignore[union-attr]
            logger.info("TrainingDataBot.export_dataset: file written to '%s'.", path)
            return {"file": path}

    async def quick_process(
        self,
        source: str | List[str],
        output_path: str | Path,
        task_types: Optional[List[TaskType]] = None,
        fmt: ExportFormat = ExportFormat.JSONL,
        split: bool = False,
        dataset_name: str = "quick-dataset",
    ) -> Dict[str, Path]:
        """One-liner: load → process → evaluate → export.

        Args:
            source:       Single path/URL string or list of sources.
            output_path:  Output file path or directory.
            task_types:   Task types for generation (default: QA + Summarization).
            fmt:          Export format (default JSONL).
            split:        Whether to split into train/val/test.
            dataset_name: Name for the resulting dataset.

        Returns:
            Dict of exported file paths (same structure as ``export_dataset``).

        Example::

            async with TrainingDataBot() as bot:
                paths = await bot.quick_process(
                    "whitepaper.pdf",
                    "./out",
                    task_types=[TaskType.QA_GENERATION],
                    split=True,
                )
                print(paths["train"])
        """
        self._assert_initialised()
        if task_types is None:
            task_types = [TaskType.QA_GENERATION, TaskType.SUMMARIZATION]

        sources = [source] if isinstance(source, str) else source
        dataset = await self.run_pipeline(sources, task_types, dataset_name)
        return await self.export_dataset(dataset, output_path, fmt, split)

    def get_statistics(self) -> Dict[str, Any]:
        """Return a summary of the current session's activity.

        Returns:
            Dict containing dataset counts, example totals, quality averages,
            and per-dataset breakdowns.
        """
        datasets = list(self._datasets.values())
        jobs = list(self._jobs.values())

        total_examples = sum(len(ds.examples) for ds in datasets)
        total_tokens = sum(ds.total_tokens or 0 for ds in datasets)
        quality_scores = [
            ds.quality_report.overall_score
            for ds in datasets
            if ds.quality_report is not None
        ]
        avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

        return {
            "session": {
                "dataset_count": len(datasets),
                "job_count": len(jobs),
                "total_examples": total_examples,
                "total_tokens": total_tokens,
                "average_quality_score": avg_quality,
            },
            "jobs": {
                j_id: {
                    "status": j.status,
                    "progress": j.progress,
                    "sources": j.sources,
                }
                for j_id, j in self._jobs.items()
            },
            "datasets": {
                d_id: {
                    "name": ds.name,
                    "examples": len(ds.examples),
                    "status": ds.status,
                    "quality": ds.quality_report.overall_score if ds.quality_report else None,
                }
                for d_id, ds in self._datasets.items()
            },
        }
