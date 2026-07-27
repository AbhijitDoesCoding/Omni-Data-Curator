"""
omnidata_factory
================
Enterprise-grade Training Data Curation Bot for LLM fine-tuning and
hybrid RAG ingestion.

OmniData-Factory orchestrates the complete lifecycle of structured training-
data production:

1. **Ingest** — load documents from file paths or URLs via ``UnifiedLoader``.
2. **Chunk**  — segment text using fixed-size or sentence-boundary strategies.
3. **Generate** — fan out AI generation tasks (Q&A, summarisation, etc.)
                  across all chunks concurrently.
4. **Evaluate** — score every ``TrainingExample`` and produce a ``QualityReport``.

Quick Start
-----------
::

    import asyncio
    from omnidata_factory import TrainingDataBot, TaskType

    async def main():
        async with TrainingDataBot() as bot:
            dataset = await bot.run_pipeline(
                sources=["https://example.com", "/data/report.pdf"],
                task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
                dataset_name="my-finetune-dataset",
            )
            print(f"Examples  : {len(dataset.examples)}")
            print(f"Quality   : {dataset.quality_report.overall_score:.2%}")
            print(f"Tokens    : {dataset.total_tokens:,}")

    asyncio.run(main())

Package Layout
--------------
::

    omnidata_factory/
    ├── __init__.py     ← You are here (public API)
    ├── exceptions.py   ← Custom exception hierarchy
    ├── models.py       ← Pydantic v2 data models & enums
    ├── sources.py      ← Document loaders & UnifiedLoader router
    └── bot.py          ← TrainingDataBot orchestrator & helpers

Extending the AI Client
-----------------------
The ``MockAIClient`` is a deterministic stub.  Wire a real provider by
subclassing ``BaseAIClient`` from ``omnidata_factory.bot``::

    from omnidata_factory.bot import BaseAIClient, TextChunk, TaskTemplate, TaskResult

    class OpenAIClient(BaseAIClient):
        async def generate(self, chunk: TextChunk, template: TaskTemplate) -> TaskResult:
            ...  # call openai.AsyncOpenAI here
"""

__version__: str = "1.0.0"
__author__: str = "AbhijitDoesCoding"
__license__: str = "MIT"
__all__ = [
    # ── Orchestrator ─────────────────────────────────────────────────
    "TrainingDataBot",
    # ── Loaders ──────────────────────────────────────────────────────
    "UnifiedLoader",
    "DocumentLoader",
    "PDFLoader",
    "WebLoader",
    # ── Domain models ────────────────────────────────────────────────
    "Document",
    "TextChunk",
    "TaskTemplate",
    "TaskResult",
    "TrainingExample",
    "Dataset",
    "QualityReport",
    # ── Enumerations ─────────────────────────────────────────────────
    "DocumentType",
    "TaskType",
    "QualityMetric",
    "DatasetStatus",
    "ChunkStrategy",
    # ── Exceptions ───────────────────────────────────────────────────
    "TrainingDataBotError",
    "DocumentLoadError",
    "UnsupportedSourceError",
    "ProcessingError",
    "QualityEvaluationError",
]

# Orchestrator
from omnidata_factory.bot import TrainingDataBot  # noqa: E402

# Loaders
from omnidata_factory.sources import (  # noqa: E402
    DocumentLoader,
    PDFLoader,
    UnifiedLoader,
    WebLoader,
)

# Domain models
from omnidata_factory.models import (  # noqa: E402
    Dataset,
    Document,
    QualityReport,
    TaskResult,
    TaskTemplate,
    TextChunk,
    TrainingExample,
)

# Enumerations
from omnidata_factory.models import (  # noqa: E402
    ChunkStrategy,
    DatasetStatus,
    DocumentType,
    QualityMetric,
    TaskType,
)

# Exceptions
from omnidata_factory.exceptions import (  # noqa: E402
    DocumentLoadError,
    ProcessingError,
    QualityEvaluationError,
    TrainingDataBotError,
    UnsupportedSourceError,
)
