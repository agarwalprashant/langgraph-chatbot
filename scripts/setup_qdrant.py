"""Create the Qdrant collection and payload indexes for PDF retrieval.

Run once per environment before serving PDF uploads:
    .venv/bin/python scripts/setup_qdrant.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv(PROJECT_ROOT / ".env")

from persistence import EMBEDDING_DIMENSIONS, qdrant_api_key, qdrant_collection_name, qdrant_url


def main() -> None:
    client = QdrantClient(url=qdrant_url(), api_key=qdrant_api_key())
    collection_name = qdrant_collection_name()
    try:
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_DIMENSIONS,
                    distance=models.Distance.COSINE,
                ),
                on_disk_payload=True,
            )
        for field_name in ("thread_id", "filename"):
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        print(f"Qdrant collection '{collection_name}' is ready.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
