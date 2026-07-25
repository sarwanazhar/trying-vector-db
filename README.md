# Local Embeddings Vector Search

A semantic product search engine using **local embeddings** (bge-small-en-v1.5) and **Qdrant** vector database. Search products by meaning, not just keywords.

## Quick Start

```bash
git clone https://github.com/sarwanazhar/trying-vector-db.git && cd trying-vector-db && docker-compose up -d && pnpm install && pnpm dev
```

This single command will clone, start Qdrant, install deps, and launch the server at `http://localhost:3000`.

## How It Works

1. Start Qdrant (Docker) — vector database
2. Click **"Seed / Reset Product Database"** on the UI — generates embeddings via local ONNX model and stores them in Qdrant
3. Type natural language queries — the server converts your query to a vector and finds the most semantically similar products

## Commands

| Action | Command |
|--------|---------|
| Start Qdrant | `docker compose up -d` |
| Install deps | `pnpm install` |
| Run server | `pnpm dev` |
| Seed catalog | `POST /api/seed` |
| Search | `GET /api/search?q=your+query` |
