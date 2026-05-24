"""Embed a single image with CLIP ViT-B-32 (512-dim)."""
from pathlib import Path
import sys

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

MODEL_NAME = "clip-ViT-B-32"  # 512-dim

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

model = SentenceTransformer(MODEL_NAME, device=device)

image_path = sys.argv[1] if len(sys.argv) > 1 else "images/test.jpg"
if not Path(image_path).exists():
    sys.exit(f"Image not found: {image_path}  (drop one in images/ or pass a path)")

image = Image.open(image_path).convert("RGB")
image.thumbnail((224, 224))

embedding = model.encode(image, normalize_embeddings=True)

print("Embedding dimension:", len(embedding))
print(embedding[:10])
