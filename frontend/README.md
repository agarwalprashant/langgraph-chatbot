# Next.js frontend

This is the browser client for the LangGraph Python backend.

## Start it

1. Set the Auth0 values in `.env.local`. Add `API_BASE_URL` (see `.env.local.example`) if the API is not at `http://127.0.0.1:8000`.
2. Run `npm install`.
3. Run `npm run dev` and open `http://localhost:3000`.

Start the matching Python API from the parent `chatbot-in-langgraph` directory:

```bash
.venv/bin/python -m pip install -r api-requirements.txt
.venv/bin/uvicorn api:app --reload --port 8000
```

The browser only calls the Next.js routes in `app/api`. They add the logged-in user's Auth0 access token and forward to FastAPI for chat streaming, prior messages, and PDF ingestion. FastAPI checks that the user owns the conversation. The LangGraph implementation remains in `../langgraph_backend.py`.

Chat threads persist in PostgreSQL; uploaded-PDF retrieval indexes persist in Qdrant. Follow [../PERSISTENCE.md](../PERSISTENCE.md) to provision both services before starting the API.
