from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.core.config import API_HOST, API_PORT, CORS_ORIGINS, BASE_DIR
from backend.api.routes import router

app = FastAPI(
    title="Nemotron Reasoning Challenge API",
    description="Backend for managing LoRA training and evaluation on Nemotron-3-Nano",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api", tags=["nemotron"])

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "Nemotron-3-Nano-30B"}

# ── Serve Frontend ─────────────────────────────────────────────────────
frontend_dist = BASE_DIR / "frontend" / "dist"

if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
else:
    @app.get("/")
    async def fallback_index():
        return {"message": "Frontend not built. Run 'start.bat' to build and run the application."}

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT, reload=True)
