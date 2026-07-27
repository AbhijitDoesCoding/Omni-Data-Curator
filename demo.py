import os, sys
os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

"""
demo.py — Quick demo to run OmniData-Factory locally.

Usage:
    python demo.py

This runs two examples:
  1. Inline text → full pipeline (no internet needed, instant)
  2. Load the local PDF → pipeline (requires PyMuPDF, already installed)
"""

import asyncio
import logging

# Show clean logs in the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

from omnidata_factory import (
    ChunkStrategy,
    Dataset,
    Document,
    DocumentType,
    PDFLoader,
    TaskType,
    TrainingDataBot,
)


# ──────────────────────────────────────────────────────────────────────────────
# Example 1 — Inline text (no files needed, runs in < 1 second)
# ──────────────────────────────────────────────────────────────────────────────
async def example_inline():
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Inline text -> full pipeline")
    print("=" * 60)

    raw_text = (
        "Large language models are trained on massive corpora of text data. "
        "Fine-tuning these models on domain-specific, high-quality datasets "
        "significantly improves their performance on targeted tasks. "
        "The quality of training data is one of the most important factors "
        "in determining the final model's capability and reliability. "
        "Automated data curation pipelines reduce the cost and time required "
        "to prepare fine-tuning datasets at scale."
    )

    async with TrainingDataBot(
        chunk_strategy=ChunkStrategy.SENTENCE,
        max_sentences_per_chunk=3,
        max_concurrent_tasks=5,
    ) as bot:

        # Manually create a document (bypass the loader)
        doc = Document(
            raw_text=raw_text,
            source="inline-demo",
            doc_type=DocumentType.TXT,
        )

        dataset: Dataset = await bot.process_documents(
            documents=[doc],
            task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
            dataset_name="inline-demo-dataset",
            description="Quick inline demo",
        )

    print(f"\nDataset name   : {dataset.name}")
    print(f"Status         : {dataset.status}")
    print(f"Chunks created : {dataset.chunk_count}")
    print(f"Examples made  : {len(dataset.examples)}")
    print(f"Total tokens   : {dataset.total_tokens}")
    print(f"Quality score  : {dataset.quality_report.overall_score:.2%}")
    print(f"Passed/Failed  : {dataset.quality_report.passed_count} / {dataset.quality_report.failed_count}")
    print("\n--- First 2 Training Examples ---")
    for ex in dataset.examples[:2]:
        print(f"\n  Task      : {ex.task_type}")
        print(f"  Instruction: {ex.instruction}")
        print(f"  Output    : {ex.output_text[:120]}")
        print(f"  Quality   : {ex.quality_score:.4f}")
    print("\n--- Recommendations ---")
    for rec in dataset.quality_report.recommendations:
        print(f"  * {rec}")


# ──────────────────────────────────────────────────────────────────────────────
# Example 2 — Load the local PDF file
# ──────────────────────────────────────────────────────────────────────────────
async def example_pdf():
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Local PDF -> full pipeline")
    print("=" * 60)

    PDF_PATH = "Production AI Tutorial.pdf"

    async with TrainingDataBot(
        chunk_strategy=ChunkStrategy.FIXED_SIZE,
        chunk_size=100,
        chunk_overlap=20,
        max_concurrent_tasks=8,
    ) as bot:

        # Use the bot's built-in loader to read the PDF
        documents = await bot.load_documents([PDF_PATH])

        if not documents:
            print("Could not load the PDF. Check the file path.")
            return

        doc = documents[0]
        print(f"\nPDF loaded     : {doc.source}")
        print(f"Characters     : {doc.char_count:,}")
        print(f"File size      : {doc.file_size_bytes:,} bytes")

        dataset: Dataset = await bot.process_documents(
            documents=documents,
            task_types=[
                TaskType.QA_GENERATION,
                TaskType.SUMMARIZATION,
                TaskType.CHAIN_OF_THOUGHT,
            ],
            dataset_name="pdf-tutorial-dataset",
            description="Training examples extracted from the Production AI Tutorial PDF",
        )

    print(f"\nDataset name   : {dataset.name}")
    print(f"Status         : {dataset.status}")
    print(f"Chunks created : {dataset.chunk_count}")
    print(f"Examples made  : {len(dataset.examples)}")
    print(f"Total tokens   : {dataset.total_tokens:,}")
    print(f"Quality score  : {dataset.quality_report.overall_score:.2%}")
    print(f"Passed/Failed  : {dataset.quality_report.passed_count} / {dataset.quality_report.failed_count}")

    print("\n--- First 3 Training Examples ---")
    for ex in dataset.examples[:3]:
        print(f"\n  Task       : {ex.task_type}")
        print(f"  Instruction: {ex.instruction[:100]}")
        print(f"  Input      : {ex.input_text[:80]}...")
        print(f"  Output     : {ex.output_text[:120]}")
        print(f"  Quality    : {ex.quality_score:.4f}")

    print("\n--- Quality Recommendations ---")
    for rec in dataset.quality_report.recommendations:
        print(f"  * {rec}")


# ──────────────────────────────────────────────────────────────────────────────
# Example 3 — Load a web URL (needs internet)
# ──────────────────────────────────────────────────────────────────────────────
async def example_web():
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Web URL -> full pipeline")
    print("=" * 60)

    async with TrainingDataBot(
        chunk_strategy=ChunkStrategy.SENTENCE,
        max_sentences_per_chunk=5,
    ) as bot:

        dataset = await bot.run_pipeline(
            sources=["https://en.wikipedia.org/wiki/Large_language_model"],
            task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
            dataset_name="wikipedia-llm-dataset",
        )

    print(f"Examples: {len(dataset.examples)} | Quality: {dataset.quality_report.overall_score:.2%}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main():
    await example_inline()
    await example_pdf()
    # Uncomment below to test web loading (requires internet):
    # await example_web()

    print("\n" + "=" * 60)
    print("All demos completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
