# CLIP → Qdrant Image Retrieval

Local semantic image search on macOS (Apple Silicon / M-series). Embed images with OpenCLIP (via `sentence-transformers`), store vectors in Qdrant, and query them with **plain text**. Runs on the Apple GPU (MPS).

```
image / image-url
      ↓
  CLIP (ViT-B-32, MPS)
      ↓
normalized 512-d vector
      ↓
     Qdrant  ←── text query (same vector space)
```

---

## Stack

| Layer            | Choice                         |
| ---------------- | ------------------------------ |
| Python env       | `uv` venv                      |
| Model            | `clip-ViT-B-32` (512-dim)      |
| Runtime          | PyTorch **MPS** (Apple GPU)    |
| Embeddings API   | `sentence-transformers`        |
| Vector DB        | Qdrant (external, `localhost:6333`) |
| API server       | FastAPI + uvicorn              |
| HTTP / images    | httpx (async), Pillow          |

---

## Prerequisites

- **uv** — `brew install uv`
- **Qdrant** running at `localhost:6333` (managed externally — this repo does **not** start it).
  Quick start if you need one: `docker run -p 6333:6333 qdrant/qdrant`

---

## Setup

```bash
uv venv                      # creates .venv (Python 3.12)
uv pip install -r requirements.txt
```

Verify the Apple GPU is available:

```bash
.venv/bin/python test_mps.py     # expect: MPS Available: True
```

First model run downloads `clip-ViT-B-32` (~579 MB) into `~/.cache/huggingface/hub`, then loads from disk.

---

## Files

| File              | Purpose                                                            |
| ----------------- | ------------------------------------------------------------------ |
| `server.py`       | FastAPI server: index images + text search                         |
| `export_csv.py`   | Bulk-vectorize `creators-data.posts.csv` (thumbnails) into Qdrant   |
| `embed.py`        | Embed one local image (sanity check)                               |
| `batch_embed.py`  | Embed every image in `images/` and upsert                          |
| `setup_qdrant.py` | Create / recreate the `images` collection                          |
| `test_mps.py`     | Check MPS availability                                             |

---

## Running the API

```bash
.venv/bin/uvicorn server:app --port 8077        # add --reload while editing
```

> Port 8077 (not 8000) because 8000 is often taken by other local apps. Change freely.

### Endpoints

**`GET /health`**
```bash
curl -s localhost:8077/health
```

**`POST /index`** — one image
```bash
curl -s -X POST localhost:8077/index -H 'content-type: application/json' -d '{
  "thumbnail": "https://.../img.jpg",
  "profile_id": "p1",
  "code": "ABC123"
}'
```

**`POST /index_urls`** — many images, full schema per link
```bash
curl -s -X POST localhost:8077/index_urls -H 'content-type: application/json' -d '{
  "image_urls": [
    {"thumbnail":"https://.../a.jpg","profile_id":"p1","code":"A1"},
    {"thumbnail":"https://.../b.jpg","profile_id":"p2","code":"B2"}
  ]
}'
```

**`POST /search`** — query by natural text
```bash
curl -s -X POST localhost:8077/search -H 'content-type: application/json' -d '{
  "query": "woman in red dress",
  "limit": 5
}'
```

Indexing downloads URLs concurrently, batch-encodes on the GPU, and does a single Qdrant upsert. Point IDs are derived deterministically from the thumbnail URL, so re-indexing the same image **updates** rather than duplicating.

### Stored schema (Qdrant payload)

```json
{ "thumbnail": "...", "profile_id": "...", "code": "...", "_id": "..." }
```

---

## Bulk import from CSV

`creators-data.posts.csv` columns: `_id, profile, code, thumbnail` (the **thumbnail** is the image URL).

```bash
.venv/bin/python export_csv.py
.venv/bin/python export_csv.py --concurrency 8 --chunk 200 --batch-size 32
```

- Processes in chunks: concurrent download → GPU batch-encode → upsert per chunk.
- Idempotent — re-run safely to recover transient download failures (same URL = same ID).
- Failures are written to `export_errors.log`.

To wipe and reimport from scratch:

```bash
.venv/bin/python -c "from qdrant_client import QdrantClient; from qdrant_client.models import *; c=QdrantClient(host='localhost',port=6333); c.delete_collection('images'); c.create_collection('images', vectors_config=VectorParams(size=512, distance=Distance.COSINE))"
.venv/bin/python export_csv.py
```

---

## Models we used (and the alternatives)

The image **and** text are embedded by the same CLIP model into one shared vector space — that is what makes text→image search work.

| Model                    | Dim | Notes                                                       |
| ------------------------ | --- | ----------------------------------------------------------- |
| **`clip-ViT-B-32`** ←in use | 512 | Fastest, lightest (~579 MB). Good baseline retrieval.       |
| `clip-ViT-L-14`          | 768 | Much stronger semantics, ~1.7 GB, slower. Best balance.     |
| SigLIP (`google/siglip-*`) | varies | Best semantic quality. Larger, different model path.     |

**Switching models** = (1) change `MODEL_NAME` in `server.py` + `export_csv.py`, (2) update `VECTOR_SIZE` to match the new dim, (3) wipe + re-export (vectors from different models are not comparable).

---

## Learnings / decisions (the chart)

| Topic | What we learned | What we did |
| ----- | --------------- | ----------- |
| **`pillow-simd`** | Unmaintained; won't build on Apple Silicon / modern Python. Breaks the whole install. | Dropped it. Plain Pillow is fast enough. |
| **MPS** | PyTorch uses the Apple GPU via `device="mps"`. | All embedding runs on MPS; verified with `test_mps.py`. |
| **Embedding dim ↔ Qdrant** | Collection `size` **must** equal the model's output dim. ViT-B-32 → 512. | Collection created with `size=512, distance=COSINE`. |
| **Pre-resizing images** | Manually `img.thumbnail((224,224))` *before* the model throws away detail — `sentence-transformers` already resizes + center-crops. | Removed manual resize; feed full-res images. Improved scores. |
| **Prompt template** | CLIP was trained on captions like *"a photo of …"*; bare keywords align worse. | `/search` auto-wraps queries as `"a photo of {query}"`. |
| **CLIP score scale** | Cosine scores sit ~0.2–0.3 even for perfect matches — low numbers are normal. | **Judge by ranking order, not absolute score.** Eyeball top-5. |
| **Deterministic IDs** | Auto-increment IDs duplicate on re-import. | ID = hash(thumbnail URL) → re-runs update, never duplicate. |
| **Idempotent imports** | Source S3 disconnects intermittently under high concurrency. | Re-run `export_csv.py` (lower `--concurrency`) to backfill; errors logged. |
| **Qdrant lifecycle** | `recreate_collection` is deprecated. | Use `collection_exists` + `create_collection` / `delete_collection`. |
| **`client.search`** | Deprecated in current qdrant-client. | Use `client.query_points(...).points`. |
| **Port 8000** | Frequently occupied by other local apps → bind failure. | Default to `8077`. |

---

## Improving retrieval quality

In rough order of impact:

1. **Bigger model** — `clip-ViT-L-14` or SigLIP. Largest quality jump (requires re-export at the new dim).
2. **Full-res inputs** — done (no manual pre-shrink).
3. **Prompt template** — done (`"a photo of …"`).
4. **Reranking** — re-score top-50 with a stronger model.
5. **Hybrid retrieval** — combine image vectors with caption / OCR text embeddings; aggregate per creator.

---

## Folder layout

```
clip-python/
├── .venv/
├── images/                     # local images for embed.py / batch_embed.py
├── creators-data.posts.csv     # bulk source (thumbnail = image url)
├── server.py
├── export_csv.py
├── embed.py
├── batch_embed.py
├── setup_qdrant.py
├── test_mps.py
├── requirements.txt
└── README.md
```
