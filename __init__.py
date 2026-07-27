"""
OmniData-Factory
================
Enterprise-grade training data curation bot for LLM fine-tuning.

Public API:
-----------
- TrainingDataBot (Orchestrator)
- UnifiedLoader (Smart document ingestion)
- ChunkStrategy, TaskType, ExportFormat (Configuration)
- Dataset, QualityReport, ProcessingJob (Outputs)
"""

from bot import TrainingDataBot
from exceptions import (
    DocumentLoadError,
    ProcessingError,
    QualityEvaluationError,
    TrainingDataBotError,
    UnsupportedSourceError,
)
from models import (
    ChunkStrategy,
    Dataset,
    DatasetStatus,
    Document,
    DocumentType,
    ExportFormat,
    JobStatus,
    ProcessingJob,
    QualityMetric,
    QualityReport,
    TaskResult,
    TaskTemplate,
    TaskType,
    TextChunk,
    TrainingExample,
)
from sources import BaseLoader, DocumentLoader, PDFLoader, UnifiedLoader, WebLoader

__version__ = "0.2.0"
__author__ = "OmniData Team"

__all__ = [
    # Orchestrator
    "TrainingDataBot",
    
    # Configuration Enums
    "ChunkStrategy",
    "TaskType",
    "ExportFormat",
    "DocumentType",
    "QualityMetric",
    "DatasetStatus",
    "JobStatus",
    
    # Models
    "Dataset",
    "QualityReport",
    "ProcessingJob",
    "Document",
    "TextChunk",
    "TrainingExample",
    "TaskTemplate",
    "TaskResult",
    
    # Loaders
    "UnifiedLoader",
    "BaseLoader",
    "DocumentLoader",
    "PDFLoader",
    "WebLoader",
    
    # Exceptions
    "TrainingDataBotError",
    "DocumentLoadError",
    "UnsupportedSourceError",
    "ProcessingError",
    "QualityEvaluationError",
]
