# Production persistence

The application uses two specialized durable stores.

| Data | Storage | Why |
| --- | --- | --- |
| LangGraph checkpoints and chat history | `PostgresSaver` tables | Resumable, thread-scoped conversation state across API restarts and replicas. |
| Uploaded PDF chunks and embeddings | Qdrant collection | Dedicated vector search, filtered by `thread_id` to isolate each chat's documents. |

## Local production-like environment

1. Copy the PostgreSQL settings from `.env.example` into your uncommitted `.env`.
2. Start the local PostgreSQL and Qdrant services:

   ```bash
   docker compose up -d
   ```

3. Run the explicit setup commands once:

   ```bash
   .venv/bin/python scripts/setup_postgres.py
   .venv/bin/python scripts/setup_qdrant.py
   ```

4. Start the API:

   ```bash
   .venv/bin/uvicorn api:app --reload --port 8000
   ```

The setup creates LangGraph checkpoint tables plus a Qdrant cosine-similarity collection with payload indexes for `thread_id` and filename. It is intentionally a deployment command rather than request-time work.

## Deployment boundary

In a real deployment, use managed PostgreSQL plus Qdrant Cloud or a secured Qdrant cluster. Use TLS, private networking, least-privilege credentials, secret-manager supplied values, backups, and pool sizing appropriate to API replicas. Run both setup scripts as one-off release jobs before rolling out API instances.

## Moving from the earlier pgvector prototype

The application does not read old pgvector document tables after this migration. Re-upload PDFs to populate Qdrant, or run a separately reviewed offline migration before deleting any old vector data. Chat checkpoints remain in PostgreSQL and do not need to move.
