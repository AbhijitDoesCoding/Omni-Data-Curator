"""
storage.py
==========
Dataset export and train/val/test splitting for OmniData-Factory.

``DatasetExporter`` packages quality-approved ``TrainingExample`` objects
into JSONL or CSV files, with optional stratified dataset splitting.

JSONL format (HuggingFace / Axolotl / LLaMA-Factory compatible)::

    {"instruction": "...", "input": "...", "output": "...",
     "task_type": "qa_generation", "quality_score": 0.82,
     "chunk_id": "uuid-string"}

CSV format: one row per ``TrainingExample``, one column per field.

Split ratios default to 80% train / 10% val / 10% test.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from exceptions import TrainingDataBotError
from models import Dataset, ExportFormat, TrainingExample

logger = logging.getLogger(__name__)


class DatasetExporter:
    """Exports ``Dataset`` objects to disk in JSONL or CSV format.

    Supports:
    - Single-file export (``export``)
    - Automatic train / val / test split export (``export_splits``)
    - Configurable split ratios
    - Shuffle before split (default True)

    Args:
        shuffle_seed: Random seed for reproducible shuffling (default 42).

    Example::

        exporter = DatasetExporter()

        # Single JSONL file
        path = exporter.export(dataset, "./output.jsonl")

        # Train / val / test split
        paths = exporter.export_splits(dataset, "./output/", split_ratios=(0.8, 0.1, 0.1))
        print(paths)  # {"train": ..., "val": ..., "test": ...}
    """

    def __init__(self, shuffle_seed: int = 42) -> None:
        self._rng = random.Random(shuffle_seed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _example_to_dict(example: TrainingExample) -> Dict[str, object]:
        """Serialise a ``TrainingExample`` to a flat dictionary.

        Args:
            example: The example to serialise.

        Returns:
            Flat dict with all exportable fields.
        """
        return {
            "instruction": example.instruction,
            "input": example.input_text,
            "output": example.output_text,
            "task_type": (
                example.task_type
                if isinstance(example.task_type, str)
                else example.task_type.value
            ),
            "quality_score": round(example.quality_score or 0.0, 4),
            "chunk_id": str(example.chunk_id),
            "example_id": str(example.id),
        }

    def _export_jsonl(
        self,
        examples: List[TrainingExample],
        path: Path,
    ) -> Path:
        """Write examples to a JSONL file.

        Args:
            examples: List of ``TrainingExample`` objects to write.
            path:     Destination file path (created if missing).

        Returns:
            Resolved path to the written file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for example in examples:
                fh.write(json.dumps(self._example_to_dict(example), ensure_ascii=False))
                fh.write("\n")
        logger.info("DatasetExporter: wrote %d example(s) to %s", len(examples), path)
        return path

    def _export_csv(
        self,
        examples: List[TrainingExample],
        path: Path,
    ) -> Path:
        """Write examples to a CSV file.

        Args:
            examples: List of ``TrainingExample`` objects to write.
            path:     Destination file path (created if missing).

        Returns:
            Resolved path to the written file.
        """
        if not examples:
            logger.warning("DatasetExporter: no examples to write to CSV at %s.", path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            return path

        fieldnames = list(self._example_to_dict(examples[0]).keys())
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for example in examples:
                writer.writerow(self._example_to_dict(example))

        logger.info("DatasetExporter: wrote %d row(s) to %s", len(examples), path)
        return path

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def split(
        self,
        examples: List[TrainingExample],
        split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        shuffle: bool = True,
    ) -> Tuple[List[TrainingExample], List[TrainingExample], List[TrainingExample]]:
        """Partition examples into train / val / test splits.

        Args:
            examples:     List of ``TrainingExample`` objects to split.
            split_ratios: Tuple ``(train, val, test)`` — must sum to 1.0.
            shuffle:      Whether to shuffle before splitting (default True).

        Returns:
            Tuple of ``(train_examples, val_examples, test_examples)``.

        Raises:
            TrainingDataBotError: If ratios do not sum to 1.0 (±0.01 tolerance).
        """
        train_r, val_r, test_r = split_ratios
        if abs(train_r + val_r + test_r - 1.0) > 0.01:
            raise TrainingDataBotError(
                f"Split ratios must sum to 1.0; got {train_r + val_r + test_r:.3f}."
            )

        data = list(examples)
        if shuffle:
            self._rng.shuffle(data)

        n = len(data)
        train_end = int(n * train_r)
        val_end = train_end + int(n * val_r)

        train = data[:train_end]
        val = data[train_end:val_end]
        test = data[val_end:]

        logger.info(
            "DatasetExporter: split %d example(s) → train=%d, val=%d, test=%d.",
            n, len(train), len(val), len(test),
        )
        return train, val, test

    # ------------------------------------------------------------------
    # Public export API
    # ------------------------------------------------------------------

    def export(
        self,
        dataset: Dataset,
        path: str | Path,
        fmt: ExportFormat = ExportFormat.JSONL,
        quality_filter: Optional[float] = None,
    ) -> Path:
        """Export all (optionally filtered) examples to a single file.

        Args:
            dataset:        The ``Dataset`` to export.
            path:           Destination file path.
            fmt:            ``ExportFormat.JSONL`` or ``ExportFormat.CSV``.
            quality_filter: If set, only examples with ``quality_score >=
                            quality_filter`` are exported.

        Returns:
            Resolved path to the written file.

        Raises:
            TrainingDataBotError: If the dataset has no examples.
        """
        examples = dataset.examples
        if quality_filter is not None:
            before = len(examples)
            examples = [ex for ex in examples if (ex.quality_score or 0.0) >= quality_filter]
            logger.info(
                "DatasetExporter: quality filter %.2f kept %d/%d example(s).",
                quality_filter, len(examples), before,
            )

        if not examples:
            raise TrainingDataBotError(
                "Dataset has no examples to export. "
                "Run process_documents first, or lower the quality_filter."
            )

        dest = Path(path)
        if fmt == ExportFormat.JSONL or fmt == "jsonl":
            return self._export_jsonl(examples, dest)
        elif fmt == ExportFormat.CSV or fmt == "csv":
            return self._export_csv(examples, dest)
        else:
            raise TrainingDataBotError(f"Unsupported export format: '{fmt}'.")

    def export_splits(
        self,
        dataset: Dataset,
        output_dir: str | Path,
        fmt: ExportFormat = ExportFormat.JSONL,
        split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        shuffle: bool = True,
        quality_filter: Optional[float] = None,
    ) -> Dict[str, Path]:
        """Split the dataset and export each split to a separate file.

        Output files are named ``train.{ext}``, ``val.{ext}``, ``test.{ext}``
        inside ``output_dir``.

        Args:
            dataset:        The ``Dataset`` to export.
            output_dir:     Directory to write split files into.
            fmt:            Export format (JSONL or CSV).
            split_ratios:   ``(train, val, test)`` fractions summing to 1.0.
            shuffle:        Shuffle before splitting (default True).
            quality_filter: Optional minimum quality score filter.

        Returns:
            Dict ``{"train": Path, "val": Path, "test": Path}``.

        Raises:
            TrainingDataBotError: If the dataset has no examples.
        """
        examples = dataset.examples
        if quality_filter is not None:
            examples = [ex for ex in examples if (ex.quality_score or 0.0) >= quality_filter]

        if not examples:
            raise TrainingDataBotError(
                "Dataset has no examples to export after quality filtering."
            )

        train_ex, val_ex, test_ex = self.split(examples, split_ratios, shuffle)
        ext = fmt if isinstance(fmt, str) else fmt.value
        out = Path(output_dir)

        write_fn = self._export_jsonl if ext == "jsonl" else self._export_csv

        paths: Dict[str, Path] = {
            "train": write_fn(train_ex, out / f"train.{ext}"),
            "val": write_fn(val_ex, out / f"val.{ext}"),
            "test": write_fn(test_ex, out / f"test.{ext}"),
        }

        logger.info(
            "DatasetExporter: splits written to '%s' (train=%d, val=%d, test=%d).",
            out, len(train_ex), len(val_ex), len(test_ex),
        )
        return paths
