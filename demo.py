"""
demo.py
=======
Smoke test and usage example for the OmniData-Factory pipeline.
"""

import asyncio
import logging
from pathlib import Path

from bot import TrainingDataBot
from exceptions import TrainingDataBotError
from models import ChunkStrategy, ExportFormat, TaskType

# Set up simple logging for the demo
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


async def main() -> None:
    print("Starting OmniData-Factory Phase 2 Demo...")

    # Create a small dummy text file for the demo
    demo_file = Path("demo_sample.txt")
    demo_file.write_text(
        "OmniData-Factory is an enterprise training data curation system. "
        "It supports ingestion from PDFs, text files, and web pages. "
        "The system uses advanced NLP for chunking and asynchronous LLM "
        "generation for high-throughput data synthesis.",
        encoding="utf-8",
    )

    try:
        # Run the pipeline (using mock model for fast offline demo)
        async with TrainingDataBot(
            ai_model="mock",
            chunk_strategy=ChunkStrategy.SENTENCE,
            max_sentences_per_chunk=2,
        ) as bot:
            
            # Quick Process: Load, Chunk, Generate, Evaluate, Export
            paths = await bot.quick_process(
                source=str(demo_file),
                output_path="./demo_output",
                task_types=[TaskType.QA_GENERATION, TaskType.SUMMARIZATION],
                split=True,
                dataset_name="demo-dataset",
            )
            
            print("\nPipeline completed successfully!")
            print("Exported files:")
            for key, path in paths.items():
                print(f"  {key}: {path}")

            stats = bot.get_statistics()
            print(f"\nSession Statistics: {stats['session']}")
            
    except TrainingDataBotError as e:
        print(f"\nPipeline failed: {e}")
    finally:
        if demo_file.exists():
            demo_file.unlink()

if __name__ == "__main__":
    asyncio.run(main())
