import asyncio
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from huggingface_hub import InferenceClient

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "generated"
OUTPUTS.mkdir(exist_ok=True)
HF_MODEL = os.getenv("HF_VIDEO_MODEL", "Wan-AI/Wan2.2-TI2V-5B")
HF_TOKEN = os.getenv("HF_TOKEN")
jobs: dict[str, dict[str, Any]] = {}

app = FastAPI(title="ahsan.ai API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    configured = bool(HF_TOKEN)
    return {
        "ok": True,
        "service": "ahsan.ai",
        "api": "online",
        "video_generation": "ready" if configured else "needs_hf_token",
        "provider": "Hugging Face Inference Providers",
        "model": HF_MODEL,
        "message": "Hugging Face video model is configured." if configured else "Backend is online. Add HF_TOKEN in Railway Variables to enable real video generation.",
    }


@app.get("/api/capabilities")
def capabilities():
    configured = bool(HF_TOKEN)
    return {
        "backend": True,
        "provider": "huggingface",
        "provider_configured": configured,
        "real_inference_adapter": True,
        "model": HF_MODEL,
        "text_to_video": configured,
        "script_to_video": configured,
        "image_to_video": False,
        "video_to_anime": False,
        "thumbnail": False,
        "max_request_duration_seconds": 600,
        "model_output_note": "The selected hosted model generates a short clip per inference request; a 10-minute finished film requires multiple scene generations and editing.",
    }


async def run_video_job(job_id: str, prompt: str):
    try:
        jobs[job_id].update(status="processing", progress=5, message="Sending prompt to the hosted video model…")
        client = InferenceClient(
            provider="auto",
            api_key=HF_TOKEN,
            timeout=900,
        )
        video_bytes = await asyncio.to_thread(
            client.text_to_video,
            prompt,
            model=HF_MODEL,
        )
        if not video_bytes:
            raise RuntimeError("The model returned an empty video.")
        output = OUTPUTS / f"{job_id}.mp4"
        output.write_bytes(video_bytes)
        jobs[job_id].update(
            status="completed",
            progress=100,
            message="Video generated successfully.",
            video_url=f"/generated/{job_id}.mp4",
        )
    except Exception as exc:
        jobs[job_id].update(
            status="failed",
            progress=0,
            message="Video generation failed.",
            error=str(exc)[:1000],
        )


@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    mode: str = Form("automatic"),
    style: str = Form("2D Cartoon"),
    language: str = Form("Hindi"),
    duration_seconds: int = Form(60),
    quality: str = Form("720p"),
    aspect_ratio: str = Form("16:9"),
    voice: str = Form("none"),
    scene_seconds: int = Form(10),
    subtitles: bool = Form(True),
    music: bool = Form(True),
    sound_effects: bool = Form(True),
    tool: str = Form("text-to-video"),
    negative_prompt: str = Form(""),
    reference_image: UploadFile | None = File(None),
):
    if len(prompt.strip()) < 3:
        raise HTTPException(status_code=422, detail="Please enter a longer prompt.")
    if duration_seconds < 1 or duration_seconds > 600:
        raise HTTPException(status_code=422, detail="Duration must be between 1 and 600 seconds (10 minutes).")
    if not HF_TOKEN:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "HF_TOKEN_REQUIRED",
                "message": "Add a Hugging Face token with Inference Providers permission to Railway Variables as HF_TOKEN.",
            },
        )
    if tool not in ("text-to-video", "script-to-video"):
        raise HTTPException(
            status_code=501,
            detail={
                "code": "TOOL_NOT_SUPPORTED_YET",
                "message": "The connected model currently supports text-to-video and script-to-video only. Image-to-video and video-to-anime are not enabled.",
            },
        )
    if reference_image is not None:
        raise HTTPException(status_code=501, detail="Reference-image conditioning is not enabled for this model adapter yet.")

    full_prompt = (
        f"{prompt.strip()}. Visual style: {style}. "
        f"Language/context: {language}. Aspect ratio preference: {aspect_ratio}. "
        f"Quality preference: {quality}."
    )
    if negative_prompt.strip():
        full_prompt += f" Avoid: {negative_prompt.strip()}."

    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Request queued.",
        "requested_duration_seconds": duration_seconds,
        "model": HF_MODEL,
    }
    asyncio.create_task(run_video_job(job_id, full_prompt))
    return {
        "job_id": job_id,
        "status": "queued",
        "model": HF_MODEL,
        "requested_duration_seconds": duration_seconds,
        "note": "This model returns a short generated clip per request; the requested duration is not a promise of a 10-minute assembled film.",
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found. Jobs are held in memory and may be lost if the service restarts.")
    return job


@app.get("/generated/{filename}")
def generated_video(filename: str):
    path = (OUTPUTS / filename).resolve()
    if path.parent != OUTPUTS.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.get("/")
def home():
    index = ROOT / "index.html"
    return FileResponse(index) if index.exists() else {"service": "ahsan.ai", "message": "Frontend file not found."}


@app.get("/{asset_path:path}")
def static_assets(asset_path: str):
    candidate = (ROOT / asset_path).resolve()
    if candidate.is_file() and ROOT.resolve() in candidate.parents:
        return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Not found")
