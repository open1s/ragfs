# PRD — ragfs: Memory RAG Framework

## Problem Statement

LLM applications like opencode lack persistent, queryable memory of the user's work — code, documents, conversations. Files change constantly, retrieval must be high-quality (hybrid dense + keyword), and the system must run embedded within the LLM app as a sidecar without adding latency to the user's workflow. Existing solutions require either network-coupled services, Python in the hot path, or simplistic single-index approaches that sacrifice retrieval quality.

## Solution

ragfs is a Rust-first memory RAG sidecar binary that watches the user's configured file paths, indexes code and documents using semantic chunking and hybrid dense+keyword search, and exposes a simple HTTP API that LLM apps (like opencode) call as a tool. It runs as a separate process on the same machine, communicating over HTTP. Multi-tenant and multi-user via logical isolation (tenant_id + user_id fields with query-time filtering).

### Binary modes

The `ragfs` binary operates in two modes:

1. **Daemon mode** (default, no subcommand) — starts the HTTP server, file watcher, ingest pipeline, and reconciliation loop.
2. **CLI mode** (subcommand: `query`, `write`, `get`, `list`, `delete`) — calls a running daemon's HTTP API and prints results.

## User Stories

1. As an **LLM app (opencode)**, I want to call a memory retrieval tool with a natural language query, so the LLM can reason over the user's files and past context.
2. As an **opencode user**, I want my code and documentation automatically indexed when I open a project, so memory retrieval is always up-to-date without manual effort.
3. As an **opencode user**, I want memory retrieval to span both my current conversation and all past sessions, so the LLM has full contextual awareness.
4. As an **opencode user**, I want file changes (create, modify, delete) reflected in memory retrieval within seconds, so the LLM's context never goes stale.
5. As an **opencode user**, I want my memory isolated by user on a shared machine, so other users on the same system cannot read my data.
6. As an **opencode user**, I want to configure which paths are watched (global defaults + per-project overrides), so I control what enters my memory.
7. As an **opencode user**, I want files indexed in the background without blocking file operations, so the system stays responsive.
8. As an **opencode developer**, I want memory chunks to have stable IDs across file versions, so retrieval results remain meaningful when files change.
9. As an **opencode developer**, I want a simple write API to persist structured memory entries (meeting notes, user facts), so long-term memory can be curated.
10. As an **opencode user**, I want irrelevant chunks to naturally expire via TTL, so memory doesn't grow unbounded and stale entries don't pollute results.
11. As an **opencode operator**, I want the system to degrade gracefully when one index is temporarily unavailable, so single-component failures don't take down the whole app.
12. As an **opencode user**, I want hybrid search that combines semantic similarity and keyword matching, so retrieval accuracy is better than either alone.
13. As an **opencode developer**, I want a clear tool schema (JSON) describing the memory retrieval interface, so the LLM knows how to call it.
14. As an **opencode user**, I want existing folders indexed on startup, so memory is available immediately.
15. As an **opencode developer**, I want the embedding model to be swappable via config (OpenAI-compatible API), so different backends can be used without code changes.
16. As an **opencode operator**, I want batch embedding when file volume is high, so embedding throughput scales under load.
17. As an **opencode developer**, I want tenant_id and user_id injected server-side from auth context, so LLM queries cannot spoof identity.
18. As an **opencode user**, I want file deletion from the mount to eventually remove chunks (via TTL), so deleted files stop appearing in results automatically.
19. As an **opencode developer**, I want reconciliation between the two indexes to fix drift from partial failures, so the system self-heals.
20. As an **opencode developer**, I want session-scoped (episodic) and long-term (persistent) memory queried together and merged, so short-term context and long-term knowledge both inform retrieval.
21. As an **opencode operator**, I want per-tenant rate limiting to prevent noisy tenants from degrading the service.
22. As an **opencode operator**, I want an optional shared API key for inter-service auth.

## Implementation Decisions

### Crate Architecture

- **ragfs-core** — shared domain types (Chunk, Metadata, error types), trait definitions for Storage and Embedder interfaces. No external storage dependencies.
- **ragfs** (binary + library crate) — main daemon and CLI entry point, wires all modules together, runs the HTTP server.
- **ingest** — file watcher (notify 8), semantic chunker, batch embedder queue, dual writer to TurboVec and Tantivy.
- **storage** — TurboVec adapter (in-process quantized vector index, no server dependency), Tantivy adapter (BM25). Both stores carry full text and metadata.
- **retrieval** — hybrid search engine (dense → RRF → sparse), session+persistent result merge with graceful one-store degradation.
- **llm** — ApiEmbedder (OpenAI-compatible `/v1/embeddings` via reqwest), EmbeddingCache (FIFO bounded).
- **cli** — clap-based subcommands for querying/writing/listing memories against a running daemon.
- **config** — layered TOML config (built-in defaults → `~/.config/ragfs/config.toml` → `RAGFS_CONFIG` env var → `.ragfs.toml` project override).

### Chunk Model

A **Chunk** is the atomic unit of storage and retrieval:

```
Chunk {
  id: ChunkId,           // file_uuid + version, hash→u64 for TurboVec, string for Tantivy
  content: String,       // raw text of this chunk
  metadata: ChunkMetadata
}

ChunkMetadata {
  tenant_id: String,
  user_id: String,
  file_path: String,
  timestamp: i64,
  session_id: Option<String>,  // None = persistent, Some = session-scoped (episodic)
  expires_at: i64,             // TTL expiry (Unix timestamp)
  memory_type: Option<MemoryType>, // "note" | "fact" for write API entries
  tags: Vec<String>,
}

MemoryType { Note, Fact }
```

Text is stored in **both** TurboVec (HashMap side-table) and Tantivy (stored fields). Both stores carry the full `ChunkMetadata`.

### Ingest Pipeline

1. **File watcher** registers recursive watches on configured paths using OS-native APIs via the `notify` crate (inotify on Linux, FSEvents on macOS, ReadDirectoryChangesW on Windows). Events are debounced (coalesce same-file events within a 500ms window).
2. **Semantic chunker** splits file content at sentence and paragraph boundaries first, then respects a target token limit (~512 tokens). Works on plain text, markdown, and code.
3. **Batch embedder** (`BatchEmbedder`) queues incoming chunks. When `batch_size` (default 32) chunks are accumulated or `batch_timeout_ms` (default 500ms) elapses, a single embed API call produces embeddings for the entire batch.
4. **Dual write**: TurboVec upsert first (vector index + HashMap side-table), then Tantivy upsert. Failures are logged and retried by the reconciliation loop. File re-ingest deletes old chunks by file path before writing new ones.
5. **Backfill on startup**: configured paths are scanned and all eligible files are queued for processing through the batch embedder.

### Dual Write Consistency

Write order: TurboVec → Tantivy. If Tantivy fails, the error is logged. A background **reconciliation job** runs on a configurable interval (default 5 minutes), checking chunk existence in both stores and replaying missing entries. This is best-effort eventual consistency.

### Deletion and TTL

- Chunks are **never hard-deleted** from the API layer. `DELETE /memory/:chunk_id` sets `expires_at = now` and re-upserts the chunk — it becomes invisible to queries immediately.
- All queries carry `filter.expired = false`, which excludes chunks where `expires_at <= now`.
- A background **compaction job** (`TantivyStorage::compact()`) runs on shutdown to reclaim disk space from expired entries.
- File deletion events from the watcher trigger `delete_file_chunks()` on both stores (hard removal from the index), then re-ingest recreates chunks if the file reappears.

### Retrieval Flow

```
POST /retrieve
Headers: X-User-Id, X-Tenant-Id (required), X-Api-Key (optional)
Body: { "query": "...", "session_id": "sess-abc123", "tags": ["auth"], "top_n": 10 }

→ Query embedding via ApiEmbedder (configurable model, default text-embedding-3-small, 1536 dim)
→ TurboVec dense search via tokio::join!
→ Tantivy BM25 search via tokio::join!
→ If one store fails, warn and fall back to the other (graceful degradation)
→ RRF merge (k=60, standard RRF formula)
→ Post-filter by tags (AND semantics)
→ Session filter: persistent (session_id=null) results mixed with session-scoped
→ Return: [{ chunk_id, content, file_path, score, session_id, tags }, ...]
```

### Graceful Degradation

When one search store returns an error (e.g., corrupted index, disk full), the retrieval engine logs a warning and continues with results from the healthy store alone. If both stores fail, an empty result set is returned. This prevents single-component failures from taking down the retrieval API.

### LLM Tool Interface

The `/schema` endpoint returns an array of tool definitions in OpenAI function-calling format:

```json
[
  {
    "name": "memory_retrieve",
    "description": "Search the user's code and document memory using natural language.",
    "method": "POST",
    "path": "/retrieve",
    "parameters": {
      "type": "object",
      "properties": {
        "query": { "type": "string", "description": "Natural language search query" },
        "session_id": { "type": "string" },
        "tags": { "type": "array", "items": { "type": "string" } }
      },
      "required": ["query"]
    }
  },
  {
    "name": "memory_write",
    "description": "Store a new memory entry.",
    "method": "POST",
    "path": "/memory",
    "parameters": {
      "type": "object",
      "properties": {
        "content": { "type": "string" },
        "session_id": { "type": "string" },
        "memory_type": { "type": "string", "enum": ["note", "fact"] },
        "tags": { "type": "array", "items": { "type": "string" } }
      },
      "required": ["content"]
    }
  }
]
```

`user_id` and `tenant_id` come from request headers, not from the LLM query. This prevents identity spoofing.

### Write API

```
POST /memory
Headers: X-User-Id, X-Tenant-Id
Body: { "content": "User prefers dark mode", "memory_type": "fact", "session_id": "sess_abc", "tags": ["preference"] }

→ Content is embedded via ApiEmbedder
→ Stored in both TurboVec and Tantivy with full metadata
→ TTL defaults to 365 days (configurable)
```

```
DELETE /memory/:chunk_id
→ Reads the chunk from TurboVec
→ Sets expires_at = now
→ Re-embeds and re-upserts to both stores
→ Chunk becomes invisible on next query
```

```
GET /memory?tags=important&session_id=sess_abc&limit=20&offset=0
→ Lists chunks matching tenant+user, sorted by timestamp desc
→ Optional tag (AND) and session_id filters
```

### Multi-Tenancy

Logical isolation via `tenant_id + user_id` fields with query-time filtering in both stores. All API operations extract these from request headers (`X-Tenant-Id`, `X-User-Id`) and inject them into every query. Rate limiting is also per-tenant (sliding window, configurable max requests per window).

### Rate Limiting

Per-tenant sliding window rate limiter. Each tenant has an independent FIFO window of request timestamps. When the window is full, new requests are rejected with HTTP 429 until older requests expire out of the window. Configurable via `rate_limit_max_requests` (default 100) and `rate_limit_window_secs` (default 60).

### API Auth

1. **Required**: `X-User-Id` and `X-Tenant-Id` headers (non-empty, validated by `AuthHeaders` extractor).
2. **Optional**: `X-Api-Key` header validated against the configured `api_key`. If `api_key` is set in config, requests without a matching key are rejected with 401. The `/health` endpoint is exempt from auth.

### Embedding Cache

FIFO bounded cache wrapping the `ApiEmbedder`. Cache key is the input text. Cache lock is released during the downstream API call to avoid blocking. Default capacity is 1000 entries, configurable via `embedding_cache_size`. The batch embed path bypasses the cache.

### Configuration

Resolution order (later wins):
1. Built-in defaults
2. `~/.config/ragfs/config.toml` (platform-appropriate config dir)
3. `RAGFS_CONFIG` environment variable (TOML string)
4. `.ragfs.toml` in current or ancestor directory (field-level merge)

| Field | Default | Description |
|---|---|---|
| `tenant_id` | `"default"` | Multi-tenant namespace |
| `llm_api_key` | `""` | API key for embeddings |
| `llm_base_url` | `"https://api.openai.com/v1"` | OpenAI-compatible endpoint |
| `llm_model` | `"text-embedding-3-small"` | Embedding model (1536 dim) |
| `watched_paths` | `[]` | Directories to watch for file changes |
| `embed_batch_size` | `32` | Max texts per embedding request |
| `embed_batch_timeout_ms` | `500` | Coalesce window for batch requests |
| `ttl_seconds` | `2,592,000` (30 days) | Default memory TTL |
| `vector_dimension` | `1536` | Embedding dimension |
| `reconciliation_interval_secs` | `300` | Periodic consistency check |
| `api_listen_addr` | `"127.0.0.1:9876"` | HTTP listen address |
| `rate_limit_max_requests` | `100` | Requests per tenant per window |
| `rate_limit_window_secs` | `60` | Rate limit sliding window |
| `api_key` | `None` | Optional shared API key for extra auth |
| `embedding_cache_size` | `1000` | FIFO embedding cache entries |

## Testing Decisions

**Test philosophy**: test external behavior only — inputs and outputs of each module as a black box. No assertions on internal state or implementation details.

### Module Tests

1. **Semantic chunker** — given file text, produce correctly bounded chunks. Pure unit tests (no I/O).
2. **Embedder** — `MockEmbedder` produces deterministic fake vectors for unit/integration tests. `ApiEmbedder` tested via mocked HTTP server.
3. **TurboVec adapter** — upsert → retrieve by ID matches, search with tenant/user/session/tag filters returns only matches, `list_chunks` pagination, `delete_file_chunks` removes all chunks for a file path.
4. **Tantivy adapter** — upsert → retrieve by ID matches, BM25 search returns relevant results, `delete_file_chunks` via BooleanQuery.
5. **RRF fusion** — given two ranked lists, produce correctly merged and re-ranked list. Edge cases: empty lists, duplicate IDs across lists, ties.
6. **Embedding cache** — FIFO eviction, cache hits return cached vector without calling inner embedder.
7. **HTTP API** — correct schema in responses (array of tools), auth headers enforced (400/401/403), write-then-retrieve finds the entry, session_id scoping, tags filtering, rate limiting (429), API key middleware, list pagination.

### Integration / E2E Tests

31 unit/integration tests inline in `api/mod.rs` plus 7 E2E tests in `tests/e2e.rs` covering:
- Full lifecycle (write → retrieve → list → read → delete → verify gone) with tags, session_id, memory_type
- Tenant isolation (data from tenant A invisible to tenant B)
- Concurrent writes (20 simultaneous, all succeed)
- Minimal payload (required fields only)
- List pagination (limit/offset)
- Delete non-existent chunk (graceful OK)
- Session filter blending (persistent + session-scoped results)

### Test Infrastructure

- `MockEmbedder` — deterministic fake vectors (used by all tests, no network dependency)
- `TestApp` — in-process server with mock storage and embedder, random port allocation
- `spawn_test_server` — binds to `127.0.0.1:0`, spawns axum server on background task

## Out of Scope

- Cross-encoder reranking (RRF only in Phase 1)
- System memory layer (shared across users, Phase 2+)
- Procedural memory / how-to knowledge stores
- LLM call batching and caching (cost control features, deferred)
- Native FUSE mount (replaced by OS FS event APIs — cross-platform, no kernel extension)
- Network-accessible vector DB backends (TurboVec is in-process)
- File-level permissions or signed URLs (beyond user_id filter)
- The `multiTenant/` module from the original AGENTS.md plan (handled via field filtering instead)
- Document parsing beyond plain text (PDF, Word, etc. — plain text files only in Phase 1)

## Further Notes

**Tantivy disk space**: TTL expiry sets `expires_at = now`, making chunks invisible to queries. A periodic full index rebuild (`compact()`) reclaims disk space. This runs on graceful shutdown.

**Chunk ID alignment**: TurboVec stores chunks in a `HashMap<u64, ChunkData>` where the key is `hash(chunk_id.to_string())`. Tantivy uses the string `chunk_id` as the doc ID. The reconciliation job verifies alignment between the two stores.

**Config format**: TOML. Global at `~/.config/ragfs/config.toml` (platform-specific config dir), project override at `.ragfs.toml` (walked up from cwd).

**Binary modes**: When run without a subcommand, `ragfs` starts as a daemon. When run with `query/write/get/list/delete`, it acts as a CLI client to the daemon's HTTP API. Connection defaults to `http://127.0.0.1:9876`, configurable via `--addr` flag or `RAGFS_ADDR` env var.