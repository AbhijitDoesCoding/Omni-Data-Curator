"""
main.py
=======
FastAPI REST backend for OmniData-Factory.

Provides an API for managing background processing jobs and downloading
exported datasets.

Endpoints
---------
- POST /api/v1/jobs/upload          – Submit sources & start a job
- GET  /api/v1/jobs                 – List all jobs
- GET  /api/v1/jobs/{job_id}        – Get job status/progress
- GET  /api/v1/datasets/{id}/export – Download exported JSONL/CSV

Run locally:
    uvicorn main:app --reload
    # Swagger UI at: http://localhost:8000/docs
"""

import asyncio
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from bot import TrainingDataBot
from exceptions import ProcessingError
from models import ExportFormat, JobStatus, ProcessingJob, TaskType

# ---------------------------------------------------------------------------
# Global State & App Initialization
# ---------------------------------------------------------------------------

# We instantiate one global bot and share it across requests.
bot = TrainingDataBot(ai_model="mock")
UPLOAD_DIR = Path("./uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the lifecycle of the global TrainingDataBot."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    async with bot:
        yield
    # Cleanup uploads
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)


app = FastAPI(
    title="OmniData-Factory API",
    description="Enterprise API for synthetic training data curation.",
    version="1.0.0",
    lifespan=lifespan,
    contact={"name": "OmniData Team", "url": "https://example.com"},
)


# ---------------------------------------------------------------------------
# Background Processing
# ---------------------------------------------------------------------------


async def _run_job_background(job_id: str, sources: List[str], task_types: List[TaskType]):
    """Background task that runs the pipeline and updates job state."""
    job = bot._jobs.get(job_id)
    if not job:
        return

    job.status = JobStatus.PROCESSING
    job.started_at = datetime.now(timezone.utc)
    job.progress = 0.1

    try:
        # Load
        docs = await bot.load_documents(sources)
        if not docs:
            raise ProcessingError("Failed to load any documents.")
        job.progress = 0.2

        # Process (chunk + generate + evaluate)
        dataset = await bot.process_documents(docs, task_types, f"job-{job_id}")
        
        job.dataset_id = dataset.id
        job.progress = 1.0
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now(timezone.utc)

    except Exception as exc:
        job.status = JobStatus.FAILED
        job.error_message = str(exc)
        job.completed_at = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/api/v1/jobs/upload",
    response_model=ProcessingJob,
    tags=["Jobs"],
    summary="Submit a new curation job",
)
async def upload_job(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(default=[]),
    urls: Optional[str] = Form(None),
    tasks: str = Form("qa_generation,summarization"),
):
    """
    Submit a job by uploading files or providing URLs.
    
    - **files**: List of files to upload (PDF, TXT, HTML, JSON).
    - **urls**: Comma-separated list of URLs.
    - **tasks**: Comma-separated list of `TaskType` values.
    """
    sources: List[str] = []
    
    # Save uploaded files
    for file in files:
        if file.filename:
            file_path = UPLOAD_DIR / f"{uuid.uuid4()}_{file.filename}"
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            sources.append(str(file_path))
            
    # Add URLs
    if urls:
        sources.extend([u.strip() for u in urls.split(",") if u.strip()])
        
    if not sources:
        raise HTTPException(status_code=400, detail="No files or URLs provided.")

    # Parse task types
    try:
        task_types = [TaskType(t.strip()) for t in tasks.split(",")]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid task type. {e}")

    # Create job tracking record
    job_id = str(uuid.uuid4())
    job = ProcessingJob(
        id=uuid.UUID(job_id),
        name=f"Upload Job {job_id[:8]}",
        sources=sources,
        task_types=[t.value for t in task_types],
    )
    bot._jobs[job_id] = job

    # Dispatch to background
    background_tasks.add_task(_run_job_background, job_id, sources, task_types)
    return job


@app.get(
    "/api/v1/jobs",
    response_model=List[ProcessingJob],
    tags=["Jobs"],
    summary="List all jobs",
)
def list_jobs():
    """Retrieve the status of all submitted jobs."""
    return list(bot._jobs.values())


@app.get(
    "/api/v1/jobs/{job_id}",
    response_model=ProcessingJob,
    tags=["Jobs"],
    summary="Get job status",
)
def get_job(job_id: str):
    """Retrieve real-time status and progress for a specific job."""
    job = bot._jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get(
    "/api/v1/datasets/{dataset_id}/export",
    tags=["Datasets"],
    summary="Download dataset export",
)
async def export_dataset(
    dataset_id: str,
    fmt: ExportFormat = ExportFormat.JSONL,
    split: bool = False,
):
    """
    Export and download a completed dataset.
    
    - **fmt**: Export format (`jsonl` or `csv`).
    - **split**: If true, returns the `train` split. (Full zip export for splits is a future enhancement).
    """
    dataset = bot._datasets.get(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    if dataset.status != DatasetStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Dataset processing is not complete.")

    export_dir = UPLOAD_DIR / "exports"
    
    try:
        paths = await bot.export_dataset(
            dataset,
            output_path=export_dir,
            fmt=fmt,
            split=split
        )
        
        # Return a single file for now
        target_file = paths["train"] if split else paths["file"]
        
        return FileResponse(
            path=target_file,
            filename=target_file.name,
            media_type="application/octet-stream"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")
