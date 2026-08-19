from __future__ import annotations

import os
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

if __package__ in (None, ""):
    source_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[0] = source_root

project_root = Path(__file__).resolve().parents[2]
cache_dir = project_root / ".cache" / "matplotlib"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from movesense.runtime import LiveSessionManager

STATIC_DIR = Path(__file__).resolve().parent / "static"
database = os.getenv("REPSURE_DATABASE", os.getenv("MOVESENSE_DATABASE", str(project_root / "repsure.db")))
manager = LiveSessionManager(database)


class SessionRequest(BaseModel):
    session_id: str


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.close_all()

    app = FastAPI(title="RepSure AI", version="0.3.0", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "repsure-ai"}

    @app.post("/api/session")
    def create_session() -> dict[str, str]:
        return {"session_id": manager.create()}

    @app.post("/api/analyze")
    async def analyze(
        session_id: str = Form(...),
        exercise: str = Form(...),
        frame: UploadFile = File(...),
    ) -> dict[str, object]:
        payload = await frame.read(1_500_001)
        if len(payload) > 1_500_000:
            raise HTTPException(status_code=413, detail="Camera frame is too large")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid camera frame")
        try:
            return manager.analyze(session_id, image, exercise)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session expired; start the camera again") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/session/reset")
    def reset_session(request: SessionRequest) -> dict[str, object]:
        try:
            manager.reset(request.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc
        return {"status": "reset"}

    @app.post("/api/session/save")
    def save_session(request: SessionRequest) -> dict[str, object]:
        try:
            return manager.save(request.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc

    @app.post("/api/session/stop")
    def stop_session(request: SessionRequest) -> dict[str, str]:
        manager.remove(request.session_id)
        return {"status": "closed"}

    @app.get("/api/sessions")
    def sessions(limit: int = 20) -> list[dict[str, object]]:
        return manager.store.recent(min(max(limit, 1), 100))

    return app


app = create_app()


def run() -> None:
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    url = f"http://127.0.0.1:{port}"
    if os.getenv("OPEN_BROWSER", "1") == "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\nRepSure AI is starting: {url}\n", flush=True)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run()
