FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt api-requirements.txt ./
RUN pip install --no-cache-dir -r api-requirements.txt

# Copy only what the API runs, so secrets and local data can never end up in the image.
COPY *.py ./
COPY evals ./evals
COPY mcp-servers ./mcp-servers
COPY scripts ./scripts
COPY subgraphs ./subgraphs

RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.getenv('PORT', '8000')}/live\", timeout=4)"]

CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
