"""
models.py
=========
Core Pydantic v2 data models and enumerations for OmniData-Factory.

All domain objects inherit from ``BaseEntity``, which provides a UUID primary
key, UTC timestamps, and a flexible ``metadata`` dict.  Every model is fully
type-safe and serialisable via ``.model_dump()`` / ``.model_dump_json()``.

Enumerations
------------
- DocumentType   – supported ingestion formats
- TaskType       – LLM task categories for training-data generation
- QualityMetric  – axes used when scoring TrainingExample objects
- DatasetStatus  – lifecycle state of a Dataset
- ChunkStrategy  – text-segmentation algorithm

Models
------
BaseEntity → Document, TextChunk, TaskTemplate, TaskResult,
             TrainingExample, QualityReport, Dataset
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class DocumentType(str, Enum):
    """Supported document ingestion formats.

    Members:
        PDF:     Adobe PDF files parsed via PyMuPDF.
        TXT:     Plain-text files (.txt).
        HTML:    HTML files or web pages (tags stripped before processing).
        JSON:    JSON files (serialised as pretty-printed text).
        DOCX:    Microsoft Word documents (loader deferred to future phase).
        URL:     Remote web resources fetched via HTTP/HTTPS.
        UNKNOWN: Fallback when the type cannot be determined.
    """

    PDF = "pdf"
    TXT = "txt"
    HTML = "html"
    JSON = "json"
    DOCX = "docx"
    URL = "url"
    UNKNOWN = "unknown"


class TaskType(str, Enum):
    """LLM task categories used when generating training data.

    Members:
        QA_GENERATION:         Question-answer pairs from source text.
        SUMMARIZATION:         Abstractive or extractive summaries.
        INSTRUCTION_FOLLOWING: Instruction → response training pairs.
        CLASSIFICATION:        Text categorisation examples.
        CHAIN_OF_THOUGHT:      Step-by-step reasoning examples.
        DIALOGUE:              Multi-turn conversational exchanges.
    """

    QA_GENERATION = "qa_generation"
    SUMMARIZATION = "summarization"
    INSTRUCTION_FOLLOWING = "instruction_following"
    CLASSIFICATION = "classification"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    DIALOGUE = "dialogue"


class QualityMetric(str, Enum):
    """Axes used to score individual training examples.

    Members:
        RELEVANCE:        How well the output relates to the input context.
        COHERENCE:        Logical flow and grammatical correctness.
        FACTUAL_ACCURACY: Grounding in verifiable facts.
        DIVERSITY:        Lexical and stylistic variety across the dataset.
        COMPLETENESS:     Whether the output is a self-contained response.
    """

    RELEVANCE = "relevance"
    COHERENCE = "coherence"
    FACTUAL_ACCURACY = "factual_accuracy"
    DIVERSITY = "diversity"
    COMPLETENESS = "completeness"


class DatasetStatus(str, Enum):
    """Lifecycle state of a Dataset.

    Members:
        PENDING:    Created but not yet processed.
        PROCESSING: Active pipeline run in progress.
        COMPLETED:  Successfully processed with a quality report.
        FAILED:     Pipeline terminated with an unrecoverable error.
    """

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkStrategy(str, Enum):
    """Text-segmentation algorithm for splitting Documents into TextChunks.

    Members:
        FIXED_SIZE: Split by a fixed word/token count with optional overlap.
        SENTENCE:   Split on sentence boundaries (punctuation-aware).
        PARAGRAPH:  Split on paragraph breaks (double newlines).
        SEMANTIC:   Embedding-based semantic similarity grouping (future phase).
    """

    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SEMANTIC = "semantic"


# ---------------------------------------------------------------------------
# Base entity
# ---------------------------------------------------------------------------


class BaseEntity(BaseModel):
    """Abstract base for all OmniData-Factory domain objects.

    Provides a UUID primary key, UTC-aware timestamps, and a flexible
    ``metadata`` dict for arbitrary key-value annotations.

    Attributes:
        id:         Universally unique identifier (auto-generated).
        created_at: UTC timestamp of object creation (auto-generated).
        updated_at: UTC timestamp of last update (auto-generated; callers
                    are responsible for refreshing this on mutation).
        metadata:   Arbitrary key-value pairs for caller-defined annotations.

    Configuration:
        - ``use_enum_values=True``: stores the primitive value of each Enum.
        - ``populate_by_name=True``: allows field population by field name.
    """

    model_config = {
        "use_enum_values": True,
        "populate_by_name": True,
    }

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        description="Universally unique identifier for this entity.",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when this entity was created.",
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of the last modification.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key-value annotations set by the caller.",
    )


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------


class Document(BaseEntity):
    """Represents a single ingested source document.

    Produced by any ``BaseLoader`` implementation after a successful
    read/fetch operation.  ``char_count`` is computed automatically
    from ``raw_text`` via a Pydantic model validator.

    Attributes:
        raw_text:        The full extracted text content of the document.
        source:          Original file path or URL of the document.
        doc_type:        The detected ``DocumentType`` of the source.
        file_size_bytes: Size of the original file in bytes (optional).
        language:        ISO 639-1 language code (default ``"en"``).
        char_count:      Number of characters in ``raw_text`` (auto-computed).
    """

    raw_text: str = Field(description="Full extracted text content of the document.")
    source: str = Field(description="Original file path or URL.")
    doc_type: DocumentType = Field(description="Detected document format.")
    file_size_bytes: Optional[int] = Field(
        default=None,
        description="Size of the original file in bytes.",
    )
    language: str = Field(
        default="en",
        description="ISO 639-1 language code of the document.",
    )
    char_count: int = Field(
        default=0,
        description="Number of characters in raw_text (auto-computed).",
    )

    @model_validator(mode="after")
    def _compute_char_count(self) -> "Document":
        """Automatically populate ``char_count`` from ``raw_text``."""
        self.char_count = len(self.raw_text)
        return self


class TextChunk(BaseEntity):
    """A contiguous text segment produced by splitting a ``Document``.

    Each chunk carries back-references to its parent ``Document`` and
    tracks its character offsets so original context can be reconstructed.

    Attributes:
        document_id: UUID of the parent ``Document``.
        chunk_index: Zero-based position of this chunk within the document.
        text:        The chunk's text content.
        tokens:      Approximate word-token count of ``text``.
        start_char:  Starting character offset in the parent document.
        end_char:    Ending character offset in the parent document.
        strategy:    The ``ChunkStrategy`` used to produce this chunk.
    """

    document_id: uuid.UUID = Field(description="UUID of the parent Document.")
    chunk_index: int = Field(description="Zero-based position within the document.")
    text: str = Field(description="Text content of this chunk.")
    tokens: int = Field(description="Approximate word-token count.")
    start_char: int = Field(description="Starting character offset in the parent document.")
    end_char: int = Field(description="Ending character offset in the parent document.")
    strategy: ChunkStrategy = Field(
        default=ChunkStrategy.FIXED_SIZE,
        description="Chunking strategy used to produce this chunk.",
    )


class TaskTemplate(BaseEntity):
    """Defines the prompt structure for a specific LLM task type.

    ``TaskManager`` holds one ``TaskTemplate`` per ``TaskType`` and uses
    them to format prompts before dispatching to ``BaseAIClient``.

    Attributes:
        task_type:             The ``TaskType`` this template targets.
        system_prompt:         System-level instruction for the LLM.
        user_prompt_template:  Jinja-style template string with ``{text}``
                               placeholder for the chunk content.
        output_schema:         Expected JSON output structure (for parsers).
        max_tokens:            Maximum generation length in tokens.
        temperature:           Sampling temperature (0.0 = deterministic).
    """

    task_type: TaskType = Field(description="The task type this template targets.")
    system_prompt: str = Field(description="System-level instruction for the LLM.")
    user_prompt_template: str = Field(
        description="Prompt template with {text} placeholder for chunk content.",
    )
    output_schema: Dict[str, Any] = Field(
        default_factory=dict,
        description="Expected JSON output structure for downstream parsers.",
    )
    max_tokens: int = Field(default=1024, description="Maximum generation length in tokens.")
    temperature: float = Field(default=0.7, description="Sampling temperature.")


class TaskResult(BaseEntity):
    """Raw output from an LLM generation call for a single chunk + task.

    Attributes:
        chunk_id:             UUID of the source ``TextChunk``.
        task_type:            The ``TaskType`` that produced this result.
        raw_output:           Unprocessed text returned by the LLM.
        parsed_output:        Structured dict if the output was parseable as JSON.
        generation_latency_ms: Wall-clock time of the generation call in ms.
        model_name:           Identifier of the model that produced this result.
        prompt_tokens:        Number of tokens in the input prompt.
        completion_tokens:    Number of tokens in the generated output.
    """

    chunk_id: uuid.UUID = Field(description="UUID of the source TextChunk.")
    task_type: TaskType = Field(description="Task type that produced this result.")
    raw_output: str = Field(description="Unprocessed text returned by the LLM.")
    parsed_output: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured output if the LLM response was valid JSON.",
    )
    generation_latency_ms: float = Field(
        description="Wall-clock time of the generation call in milliseconds.",
    )
    model_name: str = Field(description="Identifier of the model used for generation.")
    prompt_tokens: int = Field(default=0, description="Tokens in the input prompt.")
    completion_tokens: int = Field(default=0, description="Tokens in the generated output.")


class TrainingExample(BaseEntity):
    """A single instruction-tuning or preference example for LLM training.

    The canonical format is ``(instruction, input_text, output_text)``,
    compatible with standard fine-tuning frameworks (Axolotl, LLaMA-Factory).

    Attributes:
        chunk_id:        UUID of the ``TextChunk`` this example was derived from.
        task_type:       The ``TaskType`` used to generate this example.
        instruction:     The task instruction or question posed to the model.
        input_text:      Context passage (typically the source chunk text).
        output_text:     The expected model response.
        quality_score:   Aggregate quality score in [0, 1] (set post-evaluation).
        quality_metrics: Per-metric scores keyed by ``QualityMetric`` string.
    """

    chunk_id: uuid.UUID = Field(description="UUID of the source TextChunk.")
    task_type: TaskType = Field(description="Task type used to generate this example.")
    instruction: str = Field(description="Task instruction or question.")
    input_text: str = Field(description="Context passage from the source chunk.")
    output_text: str = Field(description="Expected model response.")
    quality_score: Optional[float] = Field(
        default=None,
        description="Aggregate quality score in [0, 1]; populated after evaluation.",
    )
    quality_metrics: Dict[str, float] = Field(
        default_factory=dict,
        description="Per-metric quality scores keyed by QualityMetric value.",
    )


class QualityReport(BaseEntity):
    """Summary of quality evaluation results for a ``Dataset``.

    Attributes:
        dataset_id:         UUID of the evaluated ``Dataset``.
        metrics:            Mean score per ``QualityMetric`` across all examples.
        passed_count:       Number of examples at or above ``quality_threshold``.
        failed_count:       Number of examples below ``quality_threshold``.
        overall_score:      Mean of all per-metric aggregate scores in [0, 1].
        recommendations:    Actionable suggestions derived from low metric scores.
        quality_threshold:  Minimum score for an example to "pass" (default 0.65).
    """

    dataset_id: uuid.UUID = Field(description="UUID of the evaluated Dataset.")
    metrics: Dict[str, float] = Field(
        default_factory=dict,
        description="Mean score per QualityMetric across all examples.",
    )
    passed_count: int = Field(description="Number of examples that passed the quality threshold.")
    failed_count: int = Field(description="Number of examples that failed the quality threshold.")
    overall_score: float = Field(description="Mean of all per-metric aggregate scores in [0, 1].")
    recommendations: List[str] = Field(
        default_factory=list,
        description="Actionable suggestions derived from low metric scores.",
    )
    quality_threshold: float = Field(
        default=0.65,
        description="Minimum aggregate score for a passing example.",
    )


class Dataset(BaseEntity):
    """The final output artifact of the OmniData-Factory pipeline.

    Contains all produced ``TrainingExample`` objects, their ``QualityReport``,
    and provenance counters for documents and chunks.

    Attributes:
        name:           Human-readable name for this dataset.
        description:    Optional longer description of the dataset's purpose.
        task_types:     List of ``TaskType`` values used during generation.
        examples:       All ``TrainingExample`` objects in this dataset.
        status:         Current ``DatasetStatus`` lifecycle state.
        quality_report: Populated after the quality evaluation phase.
        total_tokens:   Sum of ``tokens`` across all source ``TextChunk`` objects.
        document_count: Number of source ``Document`` objects processed.
        chunk_count:    Total number of ``TextChunk`` objects produced.
    """

    name: str = Field(description="Human-readable name for this dataset.")
    description: str = Field(default="", description="Optional description of the dataset.")
    task_types: List[TaskType] = Field(
        default_factory=list,
        description="Task types used during generation.",
    )
    examples: List[TrainingExample] = Field(
        default_factory=list,
        description="All TrainingExample objects in this dataset.",
    )
    status: DatasetStatus = Field(
        default=DatasetStatus.PENDING,
        description="Current lifecycle state of the dataset.",
    )
    quality_report: Optional[QualityReport] = Field(
        default=None,
        description="Quality report populated after the evaluation phase.",
    )
    total_tokens: int = Field(
        default=0,
        description="Sum of token counts across all source TextChunks.",
    )
    document_count: int = Field(
        default=0,
        description="Number of source Documents processed.",
    )
    chunk_count: int = Field(
        default=0,
        description="Total number of TextChunks produced.",
    )


# ---------------------------------------------------------------------------
# Storage & export enumerations
# ---------------------------------------------------------------------------


class ExportFormat(str, Enum):
    """Supported export file formats for ``DatasetExporter``.

    Members:
        JSONL: JSON Lines — one JSON object per line. HuggingFace standard.
        CSV:   Comma-separated values for spreadsheet tooling.
    """

    JSONL = "jsonl"
    CSV = "csv"


# ---------------------------------------------------------------------------
# Job tracking models
# ---------------------------------------------------------------------------


class JobStatus(str, Enum):
    """Lifecycle state of a background ``ProcessingJob``.

    Members:
        PENDING:    Job created, not yet started.
        PROCESSING: Pipeline actively running.
        COMPLETED:  Pipeline finished; dataset is ready.
        FAILED:     Pipeline terminated with an unrecoverable error.
    """

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessingJob(BaseEntity):
    """Tracks the lifecycle and progress of a background pipeline job.

    Created when a job is submitted via the API or CLI.  Updated by the
    background pipeline as it moves through phases.

    Attributes:
        name:              Human-readable job label.
        status:            Current ``JobStatus`` lifecycle state.
        sources:           Original source paths / URLs submitted.
        task_types:        ``TaskType`` values requested for generation.
        progress:          Completion fraction in [0.0, 1.0].
        total_chunks:      Total chunks to process (set after chunking).
        processed_chunks:  Chunks processed so far.
        dataset_id:        UUID of the resulting ``Dataset`` (set on completion).
        error_message:     Human-readable error string (set on failure).
        started_at:        UTC timestamp when processing began.
        completed_at:      UTC timestamp when processing finished.
    """

    name: str = Field(description="Human-readable job label.")
    status: JobStatus = Field(
        default=JobStatus.PENDING,
        description="Current lifecycle state of the job.",
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Original source paths or URLs submitted.",
    )
    task_types: List[str] = Field(
        default_factory=list,
        description="TaskType values requested for generation.",
    )
    progress: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Completion fraction in [0.0, 1.0].",
    )
    total_chunks: int = Field(
        default=0,
        description="Total chunks to process (populated after chunking).",
    )
    processed_chunks: int = Field(
        default=0,
        description="Number of chunks processed so far.",
    )
    dataset_id: Optional[uuid.UUID] = Field(
        default=None,
        description="UUID of the resulting Dataset (populated on completion).",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Human-readable error description (populated on failure).",
    )
    started_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when pipeline processing began.",
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when pipeline processing finished.",
    )
