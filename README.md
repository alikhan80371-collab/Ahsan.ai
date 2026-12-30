# ahsan.ai Full-Stack Starter (Frontend + GPU API scaffold)

This package is a deployable starting point, not a hosted AI service. It includes:
- Mobile-first frontend (`public/`) with Automatic/Advanced controls.
- FastAPI backend (`backend/`) with health, submit-job, job-status and MP4 delivery routes.
- Local job queue placeholder and FFmpeg assembly guidance.
- Docker setup for the API.

## Important limits
A real text/image-to-video model must be installed and run on a compatible GPU machine. This scaffold does **not** include model weights or provide free GPU compute. Cloud GPU providers charge for compute/storage/networking unless a current free credit or trial applies. Never put provider secrets in browser JavaScript.

## Run API locally
1. Install Python 3.11+.
2. `cd backend`
3. `pip install -r requirements.txt`
4. `uvicorn app:app --host 0.0.0.0 --port 8000`

Open `http://localhost:8000/health`.

## Connect the frontend
Serve `public/` from a static host. In the frontend Backend Connection field, enter your API base URL plus `/api/generate` (example: `https://YOUR-API-DOMAIN/api/generate`).
For production, configure CORS for your exact website domain and add authentication/rate limits.

## API contract
- `POST /api/generate` accepts the project JSON and returns `{job_id,status,message}`.
- `GET /api/jobs/{job_id}` returns job state and, when complete, `video_url`.
- `GET /videos/{filename}` serves completed MP4s.

The sample worker marks jobs as `queued`; connect a real inference worker to Wan, HunyuanVideo, or another model on a GPU host before expecting generated videos.
