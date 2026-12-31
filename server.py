import asyncio
import json
import os
import uuid
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from huggingface_hub import InferenceClient
import replicate

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "generated"
OUTPUTS.mkdir(exist_ok=True)
HF_MODEL = os.getenv("HF_VIDEO_MODEL", "Wan-AI/Wan2.2-TI2V-5B")
HF_TOKEN = os.getenv("HF_TOKEN")
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
SHOTSTACK_API_KEY = os.getenv("SHOTSTACK_API_KEY")
SHOTSTACK_BASE_URL = "https://api.shotstack.io/edit/stage"
ANIME_MODEL = "tahercoolguy/diffutoon:f30bf4a6704cba69771c4476c419c5ee6ce9650d584b5c0c84deda6d9142461e"
OMNIROUTE_BASE_URL = os.getenv("OMNIROUTE_BASE_URL", "http://omniroute.railway.internal:20128").rstrip("/")
OMNIROUTE_API_KEY = os.getenv("OMNIROUTE_API_KEY")
OMNIROUTE_MODEL = os.getenv("OMNIROUTE_MODEL")
jobs: dict[str, dict[str, Any]] = {}

app = FastAPI(title="ahsan.ai API", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def improve_script_prompt(prompt: str, style: str, language: str, aspect_ratio: str) -> str:
    """Use OmniRoute's OpenAI-compatible chat API when credentials/model are configured."""
    if not (OMNIROUTE_API_KEY and OMNIROUTE_MODEL):
        return prompt
    payload = {
        "model": OMNIROUTE_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Turn the user's story into one vivid, coherent text-to-video prompt. "
                    "Preserve the story, use the requested language/context, describe visible "
                    "actions and camera movement, and do not claim to create multiple clips."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Story: {prompt}\nVisual style: {style}\nLanguage/context: {language}\n"
                    f"Aspect ratio: {aspect_ratio}\nReturn only the improved video prompt."
                ),
            },
        ],
        "temperature": 0.7,
    }
    request = Request(
        f"{OMNIROUTE_BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OMNIROUTE_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=45) as response:
            result = json.loads(response.read().decode("utf-8"))
        improved = result["choices"][0]["message"]["content"]
        return improved.strip() if isinstance(improved, str) and improved.strip() else prompt
    except (URLError, HTTPError, TimeoutError, ValueError, KeyError, IndexError):
        # Keep the original prompt usable if the optional text gateway is unavailable.
        return prompt


@app.get("/health")
def health():
    configured = bool(HF_TOKEN)
    omni_configured = bool(OMNIROUTE_API_KEY and OMNIROUTE_MODEL)
    return {
        "ok": True,
        "service": "ahsan.ai",
        "api": "online",
        "video_generation": "ready" if configured else "needs_hf_token",
        "provider": "Hugging Face Inference Providers",
        "model": HF_MODEL,
        "omniroute": "configured" if omni_configured else "deployed_but_needs_api_key_and_model",
        "replicate_anime": "configured" if REPLICATE_API_TOKEN else "needs_replicate_api_token",
        "shotstack_renderer": "configured" if SHOTSTACK_API_KEY else "needs_shotstack_api_key",
        "message": "Backend online. Configure HF_TOKEN for video inference and OMNIROUTE_API_KEY + OMNIROUTE_MODEL for OmniRoute script enhancement.",
    }


@app.get("/api/shotstack/health")
def shotstack_health():
    """Verify the Sandbox API key with a read-only Shotstack models request."""
    if not SHOTSTACK_API_KEY:
        return {
            "configured": False,
            "connected": False,
            "environment": "sandbox",
            "message": "Add SHOTSTACK_API_KEY to the Railway service variables.",
        }
    request = Request(
        f"{SHOTSTACK_BASE_URL}/models",
        headers={"x-api-key": SHOTSTACK_API_KEY, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=20) as response:
            return {
                "configured": True,
                "connected": response.status == 200,
                "environment": "sandbox",
                "status_code": response.status,
                "message": "Shotstack Sandbox API key verified.",
            }
    except HTTPError as exc:
        return {
            "configured": True,
            "connected": False,
            "environment": "sandbox",
            "status_code": exc.code,
            "message": "Shotstack rejected the Sandbox API key or account access.",
        }
    except (URLError, TimeoutError) as exc:
        return {
            "configured": True,
            "connected": False,
            "environment": "sandbox",
            "message": f"Could not reach Shotstack: {str(exc)[:240]}",
        }


@app.get("/api/capabilities")
def capabilities():
    configured = bool(HF_TOKEN)
    omni_configured = bool(OMNIROUTE_API_KEY and OMNIROUTE_MODEL)
    return {
        "backend": True,
        "provider": "huggingface",
        "provider_configured": configured,
        "real_inference_adapter": True,
        "model": HF_MODEL,
        "text_to_video": configured,
        "script_to_video": configured,
        "image_to_video": False,
        "video_to_anime": bool(REPLICATE_API_TOKEN),
        "thumbnail": False,
        "replicate_configured": bool(REPLICATE_API_TOKEN),
        "shotstack_configured": bool(SHOTSTACK_API_KEY),
        "anime_model": ANIME_MODEL,
        "omniroute_configured": omni_configured,
        "omniroute_base_url": OMNIROUTE_BASE_URL,
        "omniroute_script_enhancement": omni_configured,
        "max_request_duration_seconds": 600,
        "model_output_note": "The selected hosted model generates a short clip per inference request; a 10-minute finished film requires multiple scene generations and editing.",
    }


def _run_replicate_anime(input_path: str, prompt: str):
    """Run the pinned DiffuToon video-to-anime model and return MP4 bytes."""
    os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN or ""
    with open(input_path, "rb") as source:
        output = replicate.run(
            ANIME_MODEL,
            input={
                "prompt": prompt or "best quality, perfect anime illustration",
                "prompt_2": "best quality, perfect anime illustration, light",
                "input_video": source,
            },
        )
    if isinstance(output, (list, tuple)):
        if not output:
            raise RuntimeError("Replicate returned no output files.")
        output = output[0]
    if hasattr(output, "read"):
        data = output.read()
    elif isinstance(output, str) and output.startswith("http"):
        with urlopen(output, timeout=300) as response:
            data = response.read()
    else:
        raise RuntimeError("Replicate returned an unsupported output format.")
    if not data:
        raise RuntimeError("Replicate returned an empty video.")
    return data


async def run_anime_job(job_id: str, input_path: str, prompt: str):
    try:
        jobs[job_id].update(status="processing", progress=5, message="Uploading video to Replicate DiffuToon (A100 GPU)…")
        video_bytes = await asyncio.to_thread(_run_replicate_anime, input_path, prompt)
        output = OUTPUTS / f"{job_id}.mp4"
        output.write_bytes(video_bytes)
        jobs[job_id].update(status="completed", progress=100, message="Anime video converted successfully.", video_url=f"/generated/{job_id}.mp4")
    except Exception as exc:
        jobs[job_id].update(status="failed", progress=0, message="Replicate anime conversion failed.", error=str(exc)[:1000])
    finally:
        try:
            Path(input_path).unlink(missing_ok=True)
        except OSError:
            pass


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
    video_file: UploadFile | None = File(None),
):
    if len(prompt.strip()) < 3:
        raise HTTPException(status_code=422, detail="Please enter a longer prompt.")
    if duration_seconds < 1 or duration_seconds > 600:
        raise HTTPException(status_code=422, detail="Duration must be between 1 and 600 seconds (10 minutes).")
    if tool == "video-to-anime":
        if not REPLICATE_API_TOKEN:
            raise HTTPException(status_code=503, detail={"code": "REPLICATE_TOKEN_REQUIRED", "message": "Add REPLICATE_API_TOKEN to Railway Variables to enable video-to-anime."})
        if video_file is None:
            raise HTTPException(status_code=422, detail="Upload a source video for anime conversion.")
        suffix = Path(video_file.filename or "input.mp4").suffix or ".mp4"
        if suffix.lower() not in (".mp4", ".mov", ".m4v", ".webm", ".avi"):
            raise HTTPException(status_code=415, detail="Upload an MP4, MOV, M4V, WEBM or AVI video.")
        job_id = uuid.uuid4().hex
        input_path = str(OUTPUTS / f"{job_id}_input{suffix}")
        try:
            data = await video_file.read()
            if not data:
                raise HTTPException(status_code=422, detail="The uploaded video is empty.")
            if len(data) > 100 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Video upload limit is 100 MB.")
            Path(input_path).write_bytes(data)
        finally:
            await video_file.close()
        jobs[job_id] = {"job_id": job_id, "status": "queued", "progress": 0, "message": "Anime conversion queued.", "model": ANIME_MODEL}
        asyncio.create_task(run_anime_job(job_id, input_path, prompt.strip()))
        return {"job_id": job_id, "status": "queued", "model": ANIME_MODEL, "note": "Video-to-anime runs on Replicate A100 and is billed by actual GPU runtime."}

    if not HF_TOKEN:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "HF_TOKEN_REQUIRED",
                "message": "Add a Hugging Face token with Inference Providers permission to Railway Variables as HF_TOKEN.",
            },
        )
    if tool not in ("text-to-video", "script-to-video", "video-to-anime"):
        raise HTTPException(
            status_code=501,
            detail={
                "code": "TOOL_NOT_SUPPORTED_YET",
                "message": "The connected models currently support text-to-video, script-to-video and (when configured) video-to-anime. Image-to-video is not enabled.",
            },
        )
    if reference_image is not None:
        raise HTTPException(status_code=501, detail="Reference-image conditioning is not enabled for this model adapter yet.")

    final_prompt = prompt.strip()
    if tool == "script-to-video" and OMNIROUTE_API_KEY and OMNIROUTE_MODEL:
        final_prompt = await asyncio.to_thread(
            improve_script_prompt, final_prompt, style, language, aspect_ratio
        )

    full_prompt = (
        f"{final_prompt}. Visual style: {style}. "
        f"Language/context: {language}. Aspect ratio preference: {aspect_ratio}. "
        f"Quality preference: {quality}. "
        f"Audio/dialogue preference: {voice}. If character dialogue is requested, show the characters visibly speaking with matching mouth movement and natural conversational interaction. "
        f"Scene length preference: {scene_seconds} seconds. Subtitles: {subtitles}. Background music: {music}. Sound effects: {sound_effects}."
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
        "script_enhancement": bool(tool == "script-to-video" and OMNIROUTE_API_KEY and OMNIROUTE_MODEL),
    }
    asyncio.create_task(run_video_job(job_id, full_prompt))
    return {
        "job_id": job_id,
        "status": "queued",
        "model": HF_MODEL,
        "requested_duration_seconds": duration_seconds,
        "script_enhancement": bool(tool == "script-to-video" and OMNIROUTE_API_KEY and OMNIROUTE_MODEL),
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
