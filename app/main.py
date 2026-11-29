import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import auth, blindeval, chats, ingest, rag, search
from app.core.config import settings
from app.db.session import init_db
from app.services.elasticsearch import es_service
from app.services.llm import llm_service

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    if not es_service.verify_connection():
        raise ConnectionError("Failed to connect to Elasticsearch")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="CSC RAG Engine", version="1.0.0", lifespan=lifespan)

    app.include_router(auth.router)
    app.include_router(blindeval.router)
    app.include_router(chats.router)
    app.include_router(ingest.router)
    app.include_router(search.router)
    app.include_router(rag.router)

    @app.get("/health")
    def health_check():
        judge_enabled = False
        judge_model = settings.JUDGE_MODEL or ""
        try:
            judge_info = llm_service.resolve_judge()
            judge_enabled = True
            judge_model = judge_info["model"]
        except RuntimeError:
            pass
        return {
            "status": "ok",
            "elasticsearch": es_service.verify_connection(),
            "llm_enabled": bool(settings.LLM_API_BASE and settings.LLM_MODEL),
            "llm_model": settings.LLM_MODEL,
            "vision_enabled": bool(settings.VISION_LLM_MODEL and settings.LLM_API_BASE),
            "vision_model": settings.VISION_LLM_MODEL,
            "judge_enabled": judge_enabled,
            "judge_model": judge_model,
            "embedding_model": settings.EMBEDDING_MODEL,
        }

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def root():
        index_path = os.path.join(STATIC_DIR, "index.html")
        if os.path.isfile(index_path):
            return FileResponse(index_path)
        return {"message": "CSC RAG API", "docs": "/docs"}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
