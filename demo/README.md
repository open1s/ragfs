# ragfs — memory RAG sidecar

A Rust-first memory RAG sidecar for LLM apps. Watches file paths, indexes content with hybrid dense+sparse search, and exposes an HTTP API for memory retrieval.

```
            ┌─────────────────────────────┐
            │         ragfs daemon         │
            │  ┌──────┐   ┌──────────┐    │
files ──────┤  │watch │──►│ ingest   │    │
            │  │notify│   │ chunk    │    │
            │  └──────┘   │ embed    │    │
            │             │ store    │    │
            │             └────┬─────┘    │
            │  ┌────────────┐  │          │
            │  │ TurboVec   │◄─┤          │
            │  │ (dense)    │  │          │
            │  ├────────────┤  │          │
            │  │ Tantivy    │◄─┤          │
            │  │ (BM25)     │  │          │
            │  └─────┬──────┘  │          │
            │        │         │          │
            │  ┌─────▼──────┐  │          │
            │  │ RRF fusion │  │          │
            │  └─────┬──────┘  │          │
            │        │         │          │
   LLM ◄────┼────────┘         │          │
  client    │  HTTP API (axum) │          │
            └─────────────────────────────┘
```

## Quickstart

```bash
# Create a config
mkdir -p ~/.config/ragfs
cat > ~/.config/ragfs/config.toml <<EOF
tenant_id = "default"
llm_api_key = "sk-..."           # OpenAI-compatible API key
watched_paths = ["/path/to/docs"]
EOF

# Run
just run

# Or with verbose logging
just run-verbose
```

The daemon listens on `127.0.0.1:9876` by default.

## API

All endpoints (except `/health`) require `X-Tenant-Id` and `X-User-Id` headers. Optionally `X-Api-Key` if configured.

### `GET /schema`
Returns the available tools in OpenAI function-calling format.

### `POST /retrieve`
Hybrid (dense+sparse) search over all stored memories.

```json
{
  "query": "how does authentication work?",
  "tags": ["auth", "security"],
  "session_id": "sess_abc",
  "top_n": 10
}
```

### `POST /memory`
Write a new memory entry. Automatically embedded and indexed.

```json
{
  "content": "Authentication uses JWT bearer tokens",
  "memory_type": "fact",
  "tags": ["auth"]
}
```

### `GET /memory/{chunk_id}`
Retrieve a single memory entry by ID.

### `GET /memory`
List stored memories, most recent first.

| Param | Description |
|---|---|
| `tags` | Comma-separated tag filter (AND) |
| `limit` | Max results (default 50) |
| `offset` | Pagination offset (default 0) |

### `DELETE /memory/{chunk_id}`
Delete a single memory entry.

### `GET /health`
Liveness probe (no auth required).

## Configuration

Resolution order (later wins):

1. Built-in defaults
2. `~/.config/ragfs/config.toml`
3. `RAGFS_CONFIG` environment variable
4. `.ragfs.toml` in current or ancestor directory (field-level merge)

| Field | Default | Description |
|---|---|---|
| `tenant_id` | `"default"` | Multi-tenant namespace |
| `llm_api_key` | `""` | API key for embeddings |
| `llm_base_url` | `"https://api.openai.com/v1"` | OpenAI-compatible endpoint |
| `llm_model` | `"text-embedding-3-small"` | Embedding model |
| `watched_paths` | `[]` | Directories to watch for file changes |
| `embed_batch_size` | `32` | Max texts per embedding request |
| `embed_batch_timeout_ms` | `500` | Coalesce window for batch requests |
| `ttl_seconds` | `2,592,000` (30 days) | Memory expiry |
| `vector_dimension` | `1536` | Embedding dimension |
| `reconciliation_interval_secs` | `300` | Periodic consistency check |
| `api_listen_addr` | `"127.0.0.1:9876"` | HTTP listen address |
| `rate_limit_max_requests` | `100` | Requests per tenant per window |
| `rate_limit_window_secs` | `60` | Rate limit sliding window |
| `api_key` | `None` | Optional shared API key for extra auth |
| `embedding_cache_size` | `1000` | FIFO embedding cache entries |

### Example `.ragfs.toml` (per-project)

```toml
watched_paths = ["src", "docs"]
llm_model = "text-embedding-3-large"
ttl_seconds = 2592000
```

## Development

```bash
just check    # fmt + clippy + test
just build    # cargo build
just run      # cargo run
```

### Architecture

- **ragfs-core** — domain types (`Chunk`, `MemoryType`, `Embedder` trait, `Storage` trait), zero storage deps
- **ragfs** — the daemon binary and library:
  - `storage/` — `TurboVecStorage` (quantized vector index) + `TantivyStorage` (BM25 + stored fields)
  - `llm/` — `ApiEmbedder` (OpenAI-compatible `/v1/embeddings`), `EmbeddingCache` (FIFO)
  - `ingest/` — file watcher (notify 8), chunking, batch embedding, reconciliation loop
  - `retrieval/` — RRF fusion hybrid search engine
  - `api/` — axum 0.8 HTTP server, rate limiting, metrics, auth middleware
  - `config/` — layered config with per-project `.ragfs.toml` overrides

### Key properties

- **Hybrid search**: dense (TurboVec) + sparse (Tantivy BM25) fused via RRF
- **Post-filtering**: tenant/user/tag filtering applied after retrieval
- **TTL expiry**: metadata carries expiry timestamp, filtered at query time
- **Graceful shutdown**: flushes pending writes, compacts Tantivy index
- **Rate limiting**: per-tenant sliding window
- **Embedding cache**: FIFO bounded cache, releases lock during API call
- **File re-ingest**: deletes old chunks by file path before writing new ones
