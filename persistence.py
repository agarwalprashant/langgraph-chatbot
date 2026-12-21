"""PostgreSQL checkpoints plus Qdrant-backed PDF retrieval persistence."""

import asyncio
import os
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from qdrant_client import QdrantClient, models


EMBEDDING_DIMENSIONS = 1536
DEFAULT_QDRANT_COLLECTION = "langgraph_document_chunks"


def database_url() -> str:
    """Return the required PostgreSQL connection string without exposing it."""
    value = os.getenv("DATABASE_URL", "").strip()
    if not value.startswith(("postgresql://", "postgres://")):
        raise RuntimeError(
            "DATABASE_URL must be a PostgreSQL connection string. "
            "Run Docker Compose and copy .env.example before starting the API."
        )
    return value


def qdrant_url() -> str:
    """Return the required Qdrant HTTP(S) endpoint without exposing credentials."""
    value = os.getenv("QDRANT_URL", "").strip().rstrip("/")
    if not value.startswith(("http://", "https://")):
        raise RuntimeError("QDRANT_URL must be an HTTP(S) Qdrant endpoint.")
    return value


def qdrant_api_key() -> str | None:
    return os.getenv("QDRANT_API_KEY", "").strip() or None


def qdrant_collection_name() -> str:
    return os.getenv("QDRANT_COLLECTION", DEFAULT_QDRANT_COLLECTION).strip() or DEFAULT_QDRANT_COLLECTION


def thread_filter(thread_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="thread_id",
                match=models.MatchValue(value=thread_id),
            )
        ]
    )


@dataclass
class QdrantDocumentStore:
    """Stores each chat thread's PDF chunks as Qdrant points."""

    client: QdrantClient
    collection_name: str
    embeddings: OpenAIEmbeddings

    def replace_thread_document(
        self,
        thread_id: str,
        filename: str,
        documents: Sequence[Document],
        chunks: Sequence[Document],
    ) -> dict[str, Any]:
        if not chunks:
            raise ValueError("No text chunks could be extracted from this PDF.")

        vectors = self.embeddings.embed_documents([chunk.page_content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors.")

        # Generate vectors before deleting prior points, so an embedding-provider
        # failure cannot erase a previously indexed document.
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=thread_filter(thread_id)),
            wait=True,
        )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "thread_id": thread_id,
                        "filename": filename,
                        "document_count": len(documents),
                        "chunk_count": len(chunks),
                        "page_number": chunk.metadata.get("page", 0) + 1,
                        "content": chunk.page_content,
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
            wait=True,
        )
        return {"filename": filename, "documents": len(documents), "chunks": len(chunks)}

    def search(self, query: str, thread_id: str, limit: int = 4) -> dict[str, Any]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self.embeddings.embed_query(query),
            query_filter=thread_filter(thread_id),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        if not response.points:
            return {"error": "No PDF is indexed for this chat. Ask the user to upload one first."}

        first_payload = response.points[0].payload or {}
        return {
            "query": query,
            "source_file": str(first_payload["filename"]),
            "chunks": [
                {
                    "text": str(point.payload["content"]),
                    "page": int(point.payload["page_number"]),
                }
                for point in response.points
                if point.payload is not None
            ],
        }

    def metadata(self, thread_id: str) -> dict[str, Any]:
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=thread_filter(thread_id),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        if not points or points[0].payload is None:
            return {}
        payload = points[0].payload
        return {
            "filename": str(payload["filename"]),
            "documents": int(payload["document_count"]),
            "chunks": int(payload["chunk_count"]),
        }


class ProductionPersistence:
    """Owns the PostgreSQL checkpoint pool and Qdrant document client."""

    def __init__(self) -> None:
        self.pool: AsyncConnectionPool | None = None
        self.checkpointer: AsyncPostgresSaver | None = None
        self._documents: QdrantDocumentStore | None = None

    async def open(self) -> None:
        """Connect to PostgreSQL. Must run inside the event loop that serves requests."""
        self.pool = AsyncConnectionPool(
            conninfo=database_url(),
            min_size=int(os.getenv("POSTGRES_POOL_MIN_SIZE", "2")),
            max_size=int(os.getenv("POSTGRES_POOL_MAX_SIZE", "10")),
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
        )
        try:
            await self.pool.open(wait=True)
            self.checkpointer = AsyncPostgresSaver(self.pool)
        except Exception:
            await self.pool.close()
            raise

    async def setup(self) -> None:
        """Create the checkpoint, ownership and usage-limit tables (safe to run again)."""
        await self.checkpointer.setup()
        async with self.pool.connection() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_threads (
                    thread_id TEXT PRIMARY KEY,
                    owner_sub TEXT NOT NULL
                )
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS rate_limits (
                    owner_sub TEXT NOT NULL,
                    action TEXT NOT NULL,
                    window_start TIMESTAMPTZ NOT NULL,
                    request_count INTEGER NOT NULL,
                    PRIMARY KEY (owner_sub, action)
                )
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS daily_spend (
                    day DATE NOT NULL,
                    owner_sub TEXT NOT NULL,
                    micro_usd BIGINT NOT NULL,
                    PRIMARY KEY (day, owner_sub)
                )
            """)

    @property
    def documents(self) -> QdrantDocumentStore:
        """Create the Qdrant and embedding clients only when PDF RAG is needed."""
        if self._documents is None:
            self._documents = QdrantDocumentStore(
                client=QdrantClient(
                    url=qdrant_url(),
                    api_key=qdrant_api_key(),
                    timeout=float(os.getenv("QDRANT_TIMEOUT_SECONDS", "10")),
                ),
                collection_name=qdrant_collection_name(),
                embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
            )
        return self._documents

    async def check_health(self) -> dict[str, bool]:
        """Report whether each store is reachable and has been set up."""

        async def ready(check: Awaitable[Any]) -> bool:
            try:
                return bool(await asyncio.wait_for(check, timeout=3))
            except Exception:
                return False

        async def postgres() -> bool:
            async with self.pool.connection() as conn:
                # Fails if scripts/setup_postgres.py has not created the tables.
                await conn.execute("SELECT 1 FROM chat_threads, daily_spend, checkpoints LIMIT 1")
            return True

        def qdrant() -> bool:
            documents = self.documents
            return documents.client.collection_exists(documents.collection_name)

        postgres_ready, qdrant_ready = await asyncio.gather(
            ready(postgres()), ready(asyncio.to_thread(qdrant))
        )
        return {"postgres": postgres_ready, "qdrant": qdrant_ready}

    async def create_thread(self, owner_sub: str) -> str:
        thread_id = str(uuid.uuid4())

        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO chat_threads (thread_id, owner_sub) VALUES (%s, %s)",
                (thread_id, owner_sub),
            )

        return thread_id

    async def list_threads_for_owner(self, owner_sub: str) -> list[str]:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT thread_id
                FROM chat_threads
                WHERE owner_sub = %s
                ORDER BY thread_id
                """,
                (owner_sub,),
            )
            rows = await cursor.fetchall()

        return [row["thread_id"] for row in rows]

    async def owns_thread(self, thread_id: str, owner_sub: str) -> bool:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT 1 FROM chat_threads WHERE thread_id = %s AND owner_sub = %s",
                (thread_id, owner_sub),
            )
            return await cursor.fetchone() is not None

    async def count_request(
        self, owner_sub: str, action: str, limit: int, window_seconds: int
    ) -> int:
        """Count one request. Return 0 if allowed, else seconds until the window resets."""
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO rate_limits AS r (owner_sub, action, window_start, request_count)
                VALUES (
                    %(owner)s, %(action)s,
                    date_bin(make_interval(secs => %(window)s), now(), 'epoch'), 1
                )
                ON CONFLICT (owner_sub, action) DO UPDATE SET
                    request_count = CASE
                        WHEN r.window_start = EXCLUDED.window_start THEN r.request_count + 1
                        ELSE 1
                    END,
                    window_start = EXCLUDED.window_start
                RETURNING request_count,
                    ceil(extract(epoch FROM window_start - now()) + %(window)s)::int AS resets_in
                """,
                {"owner": owner_sub, "action": action, "window": window_seconds},
            )
            row = await cursor.fetchone()
        return 0 if row["request_count"] <= limit else max(1, row["resets_in"])

    async def reserve_spend(
        self, owner_sub: str, amount: int, user_daily_cap: int, total_monthly_cap: int
    ) -> tuple[date, str | None]:
        """Reserve micro-dollars. Return the UTC day and which cap refused it, if any."""
        async with self.pool.connection() as conn, conn.transaction():
            # One reservation at a time, so parallel requests cannot pass the check together.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('daily_spend'))")
            cursor = await conn.execute(
                """
                SELECT today,
                    COALESCE(SUM(micro_usd) FILTER (
                        WHERE day = today AND owner_sub = %s), 0) AS user_today,
                    COALESCE(SUM(micro_usd), 0) AS total_month
                FROM (SELECT (now() AT TIME ZONE 'UTC')::date AS today) AS clock
                LEFT JOIN daily_spend ON day >= date_trunc('month', today)::date
                GROUP BY today
                """,
                (owner_sub,),
            )
            row = await cursor.fetchone()
            if row["user_today"] + amount > user_daily_cap:
                return row["today"], "user"
            if row["total_month"] + amount > total_monthly_cap:
                return row["today"], "total"
            await conn.execute(
                """
                INSERT INTO daily_spend AS d (day, owner_sub, micro_usd) VALUES (%s, %s, %s)
                ON CONFLICT (day, owner_sub)
                DO UPDATE SET micro_usd = d.micro_usd + EXCLUDED.micro_usd
                """,
                (row["today"], owner_sub, amount),
            )
            return row["today"], None

    async def adjust_spend(self, owner_sub: str, day: date, change: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE daily_spend SET micro_usd = micro_usd + %s WHERE day = %s AND owner_sub = %s",
                (change, day, owner_sub),
            )

    async def close(self) -> None:
        if self._documents is not None:
            self._documents.client.close()
            self._documents = None
        if self.pool is not None:
            await self.pool.close()


_persistence: ProductionPersistence | None = None


def get_persistence() -> ProductionPersistence:
    """Return this process's persistence owner. Call open() before using PostgreSQL."""
    global _persistence
    if _persistence is None:
        _persistence = ProductionPersistence()
    return _persistence
