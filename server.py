"""FastAPI server: index image URLs into Qdrant and search them.

Run:
    .venv/bin/uvicorn server:app --reload --port 8000

Endpoints:
    GET  /health
    POST /index   {"image_url": "...", "payload": {...optional...}}
    POST /search  {"query": "text", "limit": 5}
"""
import asyncio
import hashlib
import io
from typing import Any

import httpx
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

MODEL_NAME = "clip-ViT-B-32"  # 512-dim
COLLECTION = "images"
VECTOR_SIZE = 512

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(MODEL_NAME, device=device)
client = QdrantClient(host="localhost", port=6333)

app = FastAPI(title="CLIP image indexer")


def ensure_collection() -> None:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


@app.on_event("startup")
def _startup() -> None:
    ensure_collection()


def url_to_id(url: str) -> str:
    # deterministic UUID-style id so re-indexing same url updates, not duplicates
    h = hashlib.sha1(url.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


class IndexRequest(BaseModel):
    thumbnail: str  # image url to fetch + embed
    profile_id: str | None = None
    code: str | None = None
    payload: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "thumbnail": self.thumbnail,
            "profile_id": self.profile_id,
            "code": self.code,
            **(self.payload or {}),
        }


class IndexBatchRequest(BaseModel):
    items: list[IndexRequest]
    batch_size: int = 32


class IndexUrlsRequest(BaseModel):
    image_urls: list[IndexRequest]
    batch_size: int = 32


class SearchRequest(BaseModel):
    query: str
    limit: int = 5


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": device, "model": MODEL_NAME}


@app.post("/index")
def index(req: IndexRequest) -> dict:
    try:
        resp = httpx.get(req.thumbnail, timeout=20, follow_redirects=True)
        resp.raise_for_status()
        image = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"could not load image: {e}")

    # no manual resize: let the model's own transform resize+center-crop
    vector = model.encode(image, normalize_embeddings=True).tolist()

    point_id = url_to_id(req.thumbnail)
    payload = req.to_payload()
    client.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(id=point_id, vector=vector, payload=payload)],
    )
    return {"id": point_id, "dim": len(vector), "payload": payload}


async def _fetch(aclient: httpx.AsyncClient, item: IndexRequest):
    """Download + decode one image. Returns (item, image) or (item, error str)."""
    try:
        resp = await aclient.get(item.thumbnail, timeout=20, follow_redirects=True)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return item, img
    except Exception as e:
        return item, str(e)


@app.post("/index_batch")
async def index_batch(req: IndexBatchRequest) -> dict:
    if not req.items:
        raise HTTPException(status_code=400, detail="items is empty")

    async with httpx.AsyncClient() as aclient:
        fetched = await asyncio.gather(*[_fetch(aclient, it) for it in req.items])

    ok = [(it, img) for it, img in fetched if isinstance(img, Image.Image)]
    errors = [
        {"thumbnail": it.thumbnail, "error": img}
        for it, img in fetched
        if not isinstance(img, Image.Image)
    ]

    indexed = []
    if ok:
        images = [img for _, img in ok]
        vectors = model.encode(
            images, batch_size=req.batch_size, normalize_embeddings=True
        )
        points = []
        for (it, _), vec in zip(ok, vectors):
            pid = url_to_id(it.thumbnail)
            points.append(PointStruct(id=pid, vector=vec.tolist(), payload=it.to_payload()))
            indexed.append({"id": pid, "thumbnail": it.thumbnail})
        client.upsert(collection_name=COLLECTION, points=points)

    return {"indexed": len(indexed), "failed": len(errors),
            "results": indexed, "errors": errors}


@app.post("/index_urls")
async def index_urls(req: IndexUrlsRequest) -> dict:
    """{"image_urls": [{"thumbnail","profile_id","code"}, ...]}."""
    return await index_batch(
        IndexBatchRequest(items=req.thumbnails, batch_size=req.batch_size)
    )


@app.post("/search")
def search(req: SearchRequest) -> dict:
    # CLIP aligns better with caption-style text
    text = req.query if req.query.lower().startswith("a photo") else f"a photo of {req.query}"
    qv = model.encode(text, normalize_embeddings=True).tolist()
    res = client.query_points(
        collection_name=COLLECTION, query=qv, limit=req.limit
    ).points
    return {
        "query": req.query,
        "results": [
            {"id": str(r.id), "score": r.score, "payload": r.payload} for r in res
        ],
    }
