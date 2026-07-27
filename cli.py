"""
cli.py
======
Typer CLI for OmniData-Factory.

Usage:
    python cli.py process ./docs --tasks qa_generation,summarization --output ./dataset
    python cli.py version
"""

import asyncio
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from bot import TrainingDataBot
from models import ChunkStrategy, ExportFormat, TaskType

app = typer.Typer(help="OmniData-Factory Curation CLI")
console = Console()

def parse_tasks(tasks_str: str) -> List[TaskType]:
    try:
        return [TaskType(t.strip()) for t in tasks_str.split(",")]
    except ValueError as e:
        console.print(f"[red]Error parsing tasks: {e}[/red]")
        raise typer.Exit(code=1)

@app.command()
def process(
    source: str = typer.Argument(..., help="File path or URL to process"),
    tasks: str = typer.Option("qa_generation", help="Comma-separated list of tasks"),
    output: Path = typer.Option(Path("./output"), help="Output directory or file"),
    fmt: ExportFormat = typer.Option(ExportFormat.JSONL, help="Export format (jsonl/csv)"),
    split: bool = typer.Option(False, help="Split dataset into train/val/test"),
    chunk_size: int = typer.Option(512, help="Words per chunk"),
    chunk_strategy: ChunkStrategy = typer.Option(ChunkStrategy.FIXED_SIZE, help="Chunking strategy"),
    model: str = typer.Option("mock", help="LiteLLM model string (e.g. openai/gpt-4o) or 'mock'"),
):
    """Run the curation pipeline on a source file or URL."""
    task_types = parse_tasks(tasks)
    
    async def _run():
        bot = TrainingDataBot(
            chunk_size=chunk_size,
            chunk_strategy=chunk_strategy,
            ai_model=model,
        )
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Initializing pipeline...", total=None)
            
            async with bot:
                progress.update(task, description=f"[cyan]Loading {source}...")
                docs = await bot.load_documents([source])
                if not docs:
                    console.print("[red]Failed to load source.[/red]")
                    return
                
                progress.update(task, description="[cyan]Processing documents (Chunking -> Generation -> Evaluation)...")
                dataset = await bot.process_documents(docs, task_types, "cli-dataset")
                
                progress.update(task, description="[cyan]Exporting dataset...")
                paths = await bot.export_dataset(dataset, output, fmt=fmt, split=split)
                
            progress.update(task, description="[green]Done!")
            
        # Display Results
        console.print("\n[bold green]Pipeline Completed Successfully![/bold green]\n")
        
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric")
        table.add_column("Value")
        
        table.add_row("Chunks Created", str(dataset.chunk_count))
        table.add_row("Examples Generated", str(len(dataset.examples)))
        table.add_row("Total Tokens", str(dataset.total_tokens))
        table.add_row("Quality Score", f"{dataset.quality_report.overall_score:.2%}")
        table.add_row("Passed/Failed", f"{dataset.quality_report.passed_count} / {dataset.quality_report.failed_count}")
        
        console.print(table)
        
        console.print("\n[bold cyan]Output Files:[/bold cyan]")
        for k, v in paths.items():
            console.print(f"  {k}: {v}")

    asyncio.run(_run())


@app.command()
def version():
    """Print the version of OmniData-Factory."""
    console.print("[bold]OmniData-Factory CLI[/bold] version 0.1.0")


if __name__ == "__main__":
    app()
