"""Create the Qdrant collection. ViT-B-32 => 512-dim cosine."""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

VECTOR_SIZE = 512  # clip-ViT-B-32
COLLECTION = "images"

client = QdrantClient(host="localhost", port=6333)

if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
)

print(f"Collection '{COLLECTION}' created (size={VECTOR_SIZE}, cosine)")
