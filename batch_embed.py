"""Batch-embed every image in images/ and upsert into Qdrant.

Usage:
    python batch_embed.py            # embed + upsert
    python batch_embed.py "query"    # text search after upsert
"""
from pathlib import Path
import sys

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

MODEL_NAME = "clip-ViT-B-32"  # 512-dim
COLLECTION = "images"
BATCH_SIZE = 32  # bump to 64/128 on M4 until memory pressure
IMAGE_DIR = Path("images")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

model = SentenceTransformer(MODEL_NAME, device=device)
client = QdrantClient(host="localhost", port=6333)


def load(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((224, 224))
    return img


def index_images() -> None:
    paths = sorted(p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        sys.exit(f"No images in {IMAGE_DIR}/")
    print(f"Embedding {len(paths)} images...")

    images = [load(p) for p in paths]
    vectors = model.encode(
        images,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    points = [
        PointStruct(id=i, vector=v.tolist(), payload={"filename": p.name})
        for i, (p, v) in enumerate(zip(paths, vectors))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"Upserted {len(points)} vectors.")


def search(query: str, limit: int = 5) -> None:
    qv = model.encode(query, normalize_embeddings=True)
    res = client.query_points(
        collection_name=COLLECTION,
        query=qv.tolist(),
        limit=limit,
    ).points
    print(f"\nResults for: {query!r}")
    for r in res:
        print(f"  {r.score:.4f}  {r.payload.get('filename')}")


if __name__ == "__main__":
    index_images()
    if len(sys.argv) > 1:
        search(sys.argv[1])
