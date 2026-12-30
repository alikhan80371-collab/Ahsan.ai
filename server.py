import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="ahsan.ai API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=12000)
    mode: str = "automatic"
    style: str = "2D Cartoon"
    language: str = "Hindi"
    duration_seconds: int = Field(default=60, ge=1, le=1800)
    quality: str = "720p"
    aspect_ratio: str = "16:9"
    voice: str = "none"
    scene_seconds: int = 10
    subtitles: bool = True
    music: bool = True
    sound_effects: bool = True
    tool: str = "text-to-video"
    negative_prompt: str = ""

@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "ahsan.ai",
        "api": "online",
        "video_generation": "not_configured",
        "message": "Ahsan.ai backend is online. Connect a video-generation provider to enable real video generation."
    }

@app.post("/api/generate")
def generate(request: GenerateRequest):
    # Deliberately do not fake a generated job. A real provider must be connected
    # before this endpoint can submit GPU inference work.
    provider = os.getenv("VIDEO_PROVIDER", "").strip()
    api_key = os.getenv("VIDEO_PROVIDER_API_KEY", "").strip()
    if not provider or not api_key:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "VIDEO_PROVIDER_NOT_CONFIGURED",
                "message": "Backend is online, but no video-generation provider/API key is configured yet. No video was generated.",
                "next_step": "Configure VIDEO_PROVIDER and VIDEO_PROVIDER_API_KEY in Railway Variables after choosing a provider."
            },
        )
    raise HTTPException(
        status_code=501,
        detail={
            "code": "PROVIDER_ADAPTER_REQUIRED",
            "message": f"{provider} credentials are present, but its generation adapter is not installed. No video was generated."
        },
    )

@app.get("/api/capabilities")
def capabilities():
    configured = bool(os.getenv("VIDEO_PROVIDER", "").strip() and os.getenv("VIDEO_PROVIDER_API_KEY", "").strip())
    return {
        "text_to_video": configured,
        "image_to_video": configured,
        "video_to_anime": False,
        "story_to_video": configured,
        "thumbnail": False,
        "real_inference_adapter": False,
        "provider_configured": configured,
    }

@app.get("/")
def home():
    index = ROOT / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"service": "ahsan.ai", "message": "Frontend file not found."}

@app.get("/{asset_path:path}")
def static_assets(asset_path: str):
    candidate = (ROOT / asset_path).resolve()
    if candidate.is_file() and ROOT.resolve() in candidate.parents:
        return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Not found")
