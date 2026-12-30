import os
from pathlib import Path
from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="ahsan.ai API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health():
    return {"ok": True, "service": "ahsan.ai", "api": "online", "video_generation": "not_configured", "message": "Ahsan.ai backend is online. A real video provider and inference adapter are still required."}

@app.get("/api/capabilities")
def capabilities():
    return {"backend": True, "provider_configured": bool(os.getenv("VIDEO_PROVIDER_API_KEY")), "real_inference_adapter": False, "text_to_video": False, "image_to_video": False, "video_to_anime": False, "story_to_video": False, "thumbnail": False}

@app.post("/api/generate")
async def generate(prompt: str = Form(...), mode: str = Form("automatic"), style: str = Form("2D Cartoon"), language: str = Form("Hindi"), duration_seconds: int = Form(60), quality: str = Form("720p"), aspect_ratio: str = Form("16:9"), voice: str = Form("none"), scene_seconds: int = Form(10), subtitles: bool = Form(True), music: bool = Form(True), sound_effects: bool = Form(True), tool: str = Form("text-to-video"), negative_prompt: str = Form(""), reference_image: UploadFile | None = File(None)):
    if len(prompt.strip()) < 3:
        raise HTTPException(status_code=422, detail="Please enter a longer prompt.")
    if duration_seconds < 1 or duration_seconds > 600:
        raise HTTPException(status_code=422, detail="Duration must be between 1 and 600 seconds (10 minutes).")
    raise HTTPException(status_code=503, detail={"code": "VIDEO_PROVIDER_NOT_CONFIGURED", "message": "The Ahsan.ai web app and API are online, but real video generation is not enabled. A compatible model, provider adapter and credentials are required. No video was generated."})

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
