"""
FastAPI application entry point. Defines the API and includes routers.
"""
from fastapi import FastAPI
from app.config import settings
from app.routers.search import router as search_router

def create_app() -> FastAPI:
    app = FastAPI(title="Portfolio RAG (ingest+search)")
    app.include_router(search_router)

    @app.get("/")
    def health():
        return {"ok": True, "indices": settings.INDICES_DIR}
    return app

app = create_app()