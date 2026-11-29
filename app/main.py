"""FastAPI app: upload documents, ask questions, get cited answers."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import __version__
from app.config import Settings
from app.embeddings import make_embedder
from app.ingest import UnsupportedFileError, chunk_document
from app.llm import SYSTEM_PROMPT, build_prompt, make_llm
from app.store import VectorStore

log = logging.getLogger("docuchat")
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    n: int
    document: str
    page: int | None
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder = make_embedder(settings.embedder, settings.embed_model)
        app.state.store = VectorStore(embedder, settings.data_dir)
        app.state.llm = make_llm(settings.llm_provider, settings.llm_model)
        log.info("embedder=%s llm=%s", embedder.name, type(app.state.llm).__name__)
        yield

    app = FastAPI(title="DocuChat", version=__version__, lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(request.app.state.store.documents()),
            "llm": type(request.app.state.llm).__name__,
        }

    @app.get("/documents")
    def list_documents(request: Request) -> dict[str, int]:
        return request.app.state.store.documents()

    @app.post("/documents", status_code=201)
    async def upload(request: Request, file: UploadFile = File(...)) -> dict:
        data = await file.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
        name = Path(file.filename or "upload").name
        try:
            chunks = chunk_document(name, data, settings.chunk_size, settings.chunk_overlap)
        except UnsupportedFileError as e:
            raise HTTPException(415, str(e)) from e
        except Exception as e:  # corrupt PDF etc.
            raise HTTPException(422, f"Could not read file: {e}") from e
        if not chunks:
            raise HTTPException(422, "No extractable text (scanned PDF? OCR is not supported yet).")
        store: VectorStore = request.app.state.store
        store.remove_document(name)  # re-upload replaces the old version
        added = store.add(chunks)
        return {"document": name, "chunks": added}

    @app.delete("/documents/{name}")
    def delete(request: Request, name: str) -> dict:
        removed = request.app.state.store.remove_document(name)
        if not removed:
            raise HTTPException(404, "No such document")
        return {"document": name, "removed_chunks": removed}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: Request, body: AskRequest) -> AskResponse:
        store: VectorStore = request.app.state.store
        hits = store.search(body.question, settings.top_k)
        if not hits:
            raise HTTPException(400, "Upload a document first.")
        answer = request.app.state.llm.complete(SYSTEM_PROMPT, build_prompt(body.question, hits))
        sources = [
            Source(
                n=i,
                document=h.chunk.doc_name,
                page=h.chunk.page,
                score=round(h.score, 3),
                excerpt=h.chunk.text[:300],
            )
            for i, h in enumerate(hits, start=1)
        ]
        return AskResponse(answer=answer, sources=sources)

    return app


app = create_app()
