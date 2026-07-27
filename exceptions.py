"""
exceptions.py
=============
Custom exception hierarchy for OmniData-Factory.

All package-level errors inherit from ``TrainingDataBotError`` so callers
can catch the entire family with a single ``except TrainingDataBotError``,
or narrow down to specific failure domains as needed.

Hierarchy
---------
TrainingDataBotError
├── DocumentLoadError
├── UnsupportedSourceError
├── ProcessingError
└── QualityEvaluationError
"""

from __future__ import annotations


class TrainingDataBotError(Exception):
    """Base exception for all OmniData-Factory errors.

    All custom exceptions in this package inherit from this class,
    allowing callers to catch any package-level error with a single clause.

    Args:
        message: Human-readable description of the error.
        source: Optional identifier of the resource that caused the error
            (e.g. a file path or URL). Stored as ``self.source``.

    Example:
        >>> try:
        ...     raise TrainingDataBotError("Something went wrong", source="/data/file.txt")
        ... except TrainingDataBotError as exc:
        ...     print(exc.source)
        /data/file.txt
    """

    def __init__(self, message: str, source: str | None = None) -> None:
        super().__init__(message)
        self.source: str | None = source

    def __repr__(self) -> str:
        class_name = type(self).__name__
        source_info = f", source={self.source!r}" if self.source else ""
        return f"{class_name}({str(self)!r}{source_info})"


class DocumentLoadError(TrainingDataBotError):
    """Raised when a document loader fails to read or parse a source.

    This covers I/O failures, encoding errors, corrupt files, and
    HTTP request errors from the web loader.

    Args:
        message: Human-readable description of the load failure.
        source: The file path or URL that could not be loaded.

    Example:
        >>> raise DocumentLoadError("File not found", source="/missing/file.txt")
    """


class UnsupportedSourceError(TrainingDataBotError):
    """Raised when ``UnifiedLoader`` cannot route a source to any loader.

    Occurs when the source has an unrecognized file extension or an
    unsupported URI scheme (e.g. ``ftp://``, ``s3://``).

    Args:
        message: Human-readable description of why the source is unsupported.
        source: The unrecognized source string.

    Example:
        >>> raise UnsupportedSourceError(
        ...     "No loader for '.xlsx' files", source="report.xlsx"
        ... )
    """


class ProcessingError(TrainingDataBotError):
    """Raised during the document processing or task-generation pipeline.

    Covers failures in chunking, task scheduling, AI generation calls,
    or the result-to-training-example conversion step.

    Args:
        message: Human-readable description of the processing failure.
        source: Optional context identifier (e.g. dataset name).

    Example:
        >>> raise ProcessingError("Chunking failed for empty document")
    """


class QualityEvaluationError(TrainingDataBotError):
    """Raised when the quality evaluator cannot score a set of examples.

    Common causes: empty example list, metric computation failures,
    or malformed ``TrainingExample`` objects.

    Args:
        message: Human-readable description of the evaluation failure.
        source: Optional dataset ID or name that triggered the error.

    Example:
        >>> raise QualityEvaluationError("Cannot evaluate an empty examples list")
    """
