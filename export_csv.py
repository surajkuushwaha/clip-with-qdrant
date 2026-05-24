"""Vectorize every thumbnail in creators-data.posts.csv into Qdrant.

CSV columns: _id, profile, code, thumbnail  (thumbnail = image url)

Run:
    .venv/bin/python export_csv.py
    .venv/bin/python export_csv.py --csv other.csv --chunk 64 --concurrency 24
"""
import argparse
import asyncio
import csv
import hashlib
import io

import httpx
import torch
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

MODEL_NAME = "clip-ViT-B-32"  # 512-dim
COLLECTION = "images"
VECTOR_SIZE = 512


def url_to_id(url: str) -> str:
    h = hashlib.sha1(url.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


async def fetch(aclient, sem, row):
    url = row["thumbnail"]
    async with sem:
        try:
            resp = await aclient.get(url, timeout=30, follow_redirects=True)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            return row, img
        except Exception as e:
            return row, f"ERR:{e}"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="creators-data.posts.csv")
    ap.add_argument("--chunk", type=int, default=200, help="rows per download+upsert chunk")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32, help="GPU encode batch")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device}  model={MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    client = QdrantClient(host="localhost", port=6333)

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} rows")

    sem = asyncio.Semaphore(args.concurrency)
    indexed = failed = 0
    errors = []

    async with httpx.AsyncClient() as aclient:
        for start in range(0, len(rows), args.chunk):
            chunk = rows[start:start + args.chunk]
            fetched = await asyncio.gather(*[fetch(aclient, sem, r) for r in chunk])

            ok = [(r, img) for r, img in fetched if isinstance(img, Image.Image)]
            for r, img in fetched:
                if not isinstance(img, Image.Image):
                    failed += 1
                    errors.append((r["thumbnail"], img))

            if ok:
                vectors = model.encode(
                    [img for _, img in ok],
                    batch_size=args.batch_size,
                    normalize_embeddings=True,
                )
                points = [
                    PointStruct(
                        id=url_to_id(r["thumbnail"]),
                        vector=v.tolist(),
                        payload={
                            "thumbnail": r["thumbnail"],
                            "profile_id": r.get("profile"),
                            "code": r.get("code"),
                            "_id": r.get("_id"),
                        },
                    )
                    for (r, _), v in zip(ok, vectors)
                ]
                client.upsert(collection_name=COLLECTION, points=points)
                indexed += len(points)

            print(f"  {min(start + args.chunk, len(rows))}/{len(rows)}  "
                  f"indexed={indexed} failed={failed}", flush=True)

    print(f"\nDONE  indexed={indexed}  failed={failed}")
    if errors:
        with open("export_errors.log", "w") as f:
            for url, err in errors:
                f.write(f"{url}\t{err}\n")
        print(f"wrote {len(errors)} errors -> export_errors.log")


if __name__ == "__main__":
    asyncio.run(main())
