from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import shutil
import uuid
import os
import sys
import json
from app.pipeline.analyzer import analyze_video

app = FastAPI(
    title="Boxing Analysis API",
    description="Professional boxing video analysis with punch detection and statistics",
    version="2.0.0"
)

# Ensure output directories exist
os.makedirs("outputs/videos", exist_ok=True)
os.makedirs("outputs/stats", exist_ok=True)

# Mount static files for video/stats access
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Boxing Analysis API",
        "version": "2.0.0"
    }


@app.post("/analyze")
async def analyze(file: UploadFile):
    """
    Analyze a boxing video file.

    - Detects and tracks two boxers (filters out referee and spectators)
    - Tracks both hands (left and right) for each boxer
    - Detects punches and classifies them as HEAD, BODY, BLOCK, or MISS
    - Generates annotated video with professional overlay
    - Returns statistics in JSON format
    """
    print(f"[API] Received file: {file.filename}", flush=True)
    sys.stdout.flush()

    # Validate file type
    allowed_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    file_ext = os.path.splitext(file.filename)[1].lower() if file.filename else ''
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )

    job_id = str(uuid.uuid4())

    # Use temp directory appropriate for the OS
    temp_dir = os.environ.get('TEMP', '/tmp')
    input_path = os.path.join(temp_dir, f"{job_id}.mp4")
    out_video = f"outputs/videos/{job_id}_annot.mp4"
    out_json = f"outputs/stats/{job_id}.json"

    print(f"[API] Job ID: {job_id}", flush=True)
    print(f"[API] Saving uploaded file to {input_path}", flush=True)
    sys.stdout.flush()

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"[API] Starting video analysis...", flush=True)
        sys.stdout.flush()

        # Run analysis
        stats = analyze_video(input_path, out_video, out_json)

        print(f"[API] Analysis complete! Job ID: {job_id}", flush=True)
        sys.stdout.flush()

        return {
            "job_id": job_id,
            "status": "completed",
            "annotated_video": out_video,
            "annotated_video_url": f"/outputs/videos/{job_id}_annot.mp4",
            "stats_file": out_json,
            "stats_url": f"/outputs/stats/{job_id}.json",
            "summary": stats
        }

    except Exception as e:
        print(f"[API] Error during analysis: {str(e)}", flush=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Clean up temp file
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except Exception:
                pass


@app.get("/download/video/{job_id}")
async def download_video(job_id: str):
    """Download the annotated video for a job"""
    video_path = f"outputs/videos/{job_id}_annot.mp4"

    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"boxing_analysis_{job_id}.mp4"
    )


@app.get("/download/stats/{job_id}")
async def download_stats(job_id: str):
    """Download the statistics JSON for a job"""
    stats_path = f"outputs/stats/{job_id}.json"

    if not os.path.exists(stats_path):
        raise HTTPException(status_code=404, detail="Stats not found")

    with open(stats_path, "r") as f:
        stats = json.load(f)

    return JSONResponse(content=stats)


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get the status and results of a job"""
    video_path = f"outputs/videos/{job_id}_annot.mp4"
    stats_path = f"outputs/stats/{job_id}.json"

    video_exists = os.path.exists(video_path)
    stats_exists = os.path.exists(stats_path)

    if not video_exists and not stats_exists:
        raise HTTPException(status_code=404, detail="Job not found")

    result = {
        "job_id": job_id,
        "status": "completed" if video_exists and stats_exists else "partial"
    }

    if video_exists:
        result["annotated_video_url"] = f"/outputs/videos/{job_id}_annot.mp4"

    if stats_exists:
        result["stats_url"] = f"/outputs/stats/{job_id}.json"
        with open(stats_path, "r") as f:
            result["stats"] = json.load(f)

    return result
