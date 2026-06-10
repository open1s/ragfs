# PRD — ragfs: Memory RAG Framework

## Problem Statement

LLM applications like opencode lack persistent, queryable memory of the user's work — code, documents, conversations. Files change constantly, retrieval must be high-quality (hybrid dense + keyword), and the system must run embedded within the LLM app as a sidecar without adding latency to the user's workflow. Existing solutions require either network-coupled services, Python in the hot path, or simplistic single-index approaches that sacrifice retrieval quality.

## Solution

ragfs is a Rust-first memory RAG sidecar binary that watches the user's configured file paths, indexes code and documents using semantic chunking and hybrid dense+keyword search, and exposes a simple HTTP API that LLM apps (like opencode) call as a tool. It runs as a separate process on the same machine, communicating over HTTP. Multi-tenant and multi-user via logical isolation (tenant_id + user_id fields with query-time filtering).

## User Stories

1. As an **LLM app (opencode)**, I want to call a memory retrieval tool with a natural language query, so the LLM can reason over the user's files and past context.
2. As an **opencode user**, I want my code and documentation automatically indexed when I open a project, so memory retrieval is always up-to-date without manual effort.
3. As an **opencode user**, I want memory retrieval to span both my current conversation and all past sessions, so the LLM has full contextual awareness.
4. As an **opencode user**, I want file changes (create, modify, delete) reflected in memory retrieval within seconds, so the LLM's context never goes stale.
5. As an **opencode user**, I want my memory isolated by user on a shared machine, so other users on the same system cannot read my data.
6. As an **opencode user**, I want to configure which paths are watched (global defaults + per-project overrides), so I control what enters my memory.
7. As an **opencode user**, I want large files indexed in the background without blocking file operations, so the system stays responsive.
8. As an **opencode developer**, I want memory chunks to have stable IDs across file versions, so retrieval results remain meaningful when files change.
9. As an **opencode developer**, I want a simple write API to persist structured memory entries (meeting notes, user facts), so long-term memory can be curated.
10. As an **opencode user**, I want irrelevant chunks to naturally expire via TTL, so memory doesn't grow unbounded and stale entries don't pollute results.
11. As an **opencode operator**, I want the system to degrade gracefully when one index is temporarily unavailable, so single-component failures don't take down the whole app.
12. As an **opencode user**, I want hybrid search that combines semantic similarity and keyword matching, so retrieval accuracy is better than either alone.
13. As an **opencode developer**, I want a clear tool schema (JSON) describing the memory retrieval interface, so the LLM knows how to call it.
14. As an **opencode user**, I want existing large folders backfilled incrementally (recent files first), so I don't wait forever to have my full project indexed.
15. As an **opencode developer**, I want the embedding model to run locally on CPU via ONNX INT8 quantization, so the system works offline without API costs.
16. As an **opencode operator**, I want batch embedding when file volume is high, so CPU embedding throughput scales under load.
17. As an **opencode developer**, I want tenant_id and user_id injected server-side from auth context, so LLM queries cannot spoof identity.
18. As an **opencode user**, I want file deletion from the mount to eventually remove chunks (via TTL), so deleted files stop appearing in results automatically.
19. As an **opencode developer**, I want reconciliation between the two indexes to fix drift from partial failures, so the system self-heals.
20. As an **opencode developer**, I want session-scoped (episodic) and long-term (persistent) memory queried together and merged, so short-term context and long-term knowledge both inform retrieval.

## Implementation Decisions

### Crate Architecture

- **ragfs-core** — shared domain types (Chunk, Metadata, error types), trait definitions for Storage and Embedder interfaces. This crate is linkable by opencode if an in-process integration path is needed later.
- **ragfs** (binary crate) — main entry point, wires all modules together, runs the HTTP server.
- **ingest** — file watcher, semantic chunker, batch embedder queue, dual writer to Qdrant and Tantivy.
- **storage** — Qdrant adapter (dense vector upsert/search/delete), Tantivy adapter (BM25 upsert/search/delete).
- **retrieval** — hybrid search engine (dense → RRF → sparse), session+persistent result merge.
- **embedder** — candle-core ONNX runtime wrapping all-MiniLM-L6-v2 INT8 quantized model, batch queue with threshold and timeout triggers.

### Chunk Model

A **Chunk** is the atomic unit of storage and retrieval:

```
Chunk {
  id: ChunkId,           // file_uuid + version, used as Qdrant point ID and Tantivy doc ID
  file_uuid: Uuid,       // stable per file, tracks file identity across versions
  version: u32,          // increments each time the file is re-ingested
  content: String,       // raw text of this chunk
  metadata: ChunkMetadata
}

ChunkMetadata {
  tenant_id: String,
  user_id: String,
  file_path: String,
  timestamp: DateTime<Utc>,
  session_id: Option<String>,  // None = persistent, Some = session-scoped (episodic)
  expires_at: DateTime<Utc>,   // TTL expiry
  memory_type: Option<String>, // "note" | "fact" for write API entries
}
```

Text is stored **only in Qdrant** payload. Tantivy is index-only — its doc ID equals the Chunk ID for alignment during RRF merge.

### Ingest Pipeline

1. **File watcher** registers recursive watches on configured paths using OS-native APIs via the `notify` crate (inotify on Linux, FSEvents on macOS, ReadDirectoryChangesW on Windows). Events are debounced (coalesce same-file events within a 500ms window).
2. **Semantic chunker** splits file content at sentence and paragraph boundaries first, then respects a target token limit (~512 tokens). Works on plain text, markdown, and code.
3. **Batch embedder** queues incoming chunks. When `batch_size` (default 32) chunks are accumulated or `batch_timeout_ms` (default 500ms) elapses, a single forward pass of all-MiniLM-L6-v2 (384 dim, ONNX INT8 via candle) produces embeddings for the entire batch.
4. **Dual write**: Qdrant upsert first (vector + text payload), then Tantivy upsert (text + metadata). Failures are tracked in a `pending_writes` table. Large files (>10MB) are queued for async processing and do not block the watcher response.
5. **Backfill on mount**: configured paths are scanned, files sorted by mtime descending, most recent N (configurable) processed synchronously, rest queued for background trickle-fill. Lazy on-demand indexing triggers if a query hits a file not yet indexed.

### Dual Write Consistency

Write order: Qdrant → Tantivy. If Tantivy fails, the write is logged to `pending_writes` with retry metadata. A background **reconciliation job** runs on a configurable interval (e.g. every 5 minutes), comparing Qdrant and Tantivy doc sets for each tenant/user and replaying missing entries. This is best-effort eventual consistency. Tantivy index rebuilds (for space reclamation) are triggered manually or on a schedule and reconstruct the index from Qdrant's payload as source of truth.

### Deletion and TTL

Chunks are never hard-deleted immediately. Each chunk carries an `expires_at` timestamp. Queries filter out chunks where `expires_at < now`. This applies to both Qdrant and Tantivy. A background compaction job rebuilds the Tantivy index periodically to reclaim disk space from expired entries. File deletion events from the watcher do not trigger immediate removal — the chunk's TTL simply runs out.

### Retrieval Flow

```
POST /retrieve
Headers: X-User-Id, X-Tenant-Id
Body: { "query": "how does the auth middleware work?", "session_id": "sess-abc123" }

→ Query embedding (all-MiniLM-L6-v2, 384 dim)
→ Qdrant dense search (filter: tenant_id, user_id, session_id IN [sess-abc123, null])
→ Tantivy BM25 search (same filter)
→ RRF merge (k=60, standard RRF formula)
→ Session merge: persistent (session_id=null) results mixed with session-scoped (session_id=sess-abc123) results, re-ranked by combined RRF score
→ Return: [{ chunk_id, content, file_path, score, session_id }, ...]
```

### LLM Tool Interface

The `/retrieve` endpoint also serves the **tool schema** for LLM tool registration:

```json
{
  "name": "memory_retrieve",
  "description": "Search the user's code and document memory using natural language. Returns relevant chunks ranked by relevance.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Natural language search query"
      }
    },
    "required": ["query"]
  }
}
```

`user_id` and `tenant_id` come from request headers (set by opencode based on auth context), not from the LLM query. This prevents identity spoofing.

### Write API

```
POST /memory
Headers: X-User-Id, X-Tenant-Id
Body: { "content": "User prefers dark mode", "memory_type": "fact", "tags": ["preference"] }

→ Content is chunked and embedded identically to file ingest
→ Stored with session_id=null (persistent), memory_type set
→ TTL applies same as file-based chunks
```

```
DELETE /memory/:chunk_id
→ Sets expires_at to now (TTL immediate expiry on next reconciliation cycle)
```

### Multi-Tenancy

Per-tenant Qdrant collection named `ragfs-{tenant_id}`. Within each collection, all queries include `user_id` as a filter field. This is logical isolation — sufficient for team/product use cases. No separate processes or deployments per tenant in Phase 1.

### Configuration

- Global config: `~/.ragfs/config.toml` (tenant_id, default watched paths, Qdrant URL, Tantivy index path, embedding batch size, TTL duration)
- Project override: `.ragfs.toml` in project root takes precedence for path configs
- Auth headers always supplied by opencode; no built-in auth in Phase 1

## Testing Decisions

**Test philosophy**: test external behavior only — inputs and outputs of each module as a black box. No assertions on internal state or implementation details.

### Modules to Test

1. **Semantic chunker** — given file text, produce correctly bounded chunks. Test: plain text, markdown, Python, Rust, very short files, very long lines, unicode filenames, single-paragraph vs multi-paragraph.
2. **Embedder** — given list of strings, produce list of f32 vectors. Determinism check, batch equivalence, INT8 model loading.
3. **Qdrant adapter** — upsert → retrieve by ID matches, search with filters returns only matches, delete removes from results.
4. **Tantivy adapter** — upsert → retrieve by ID matches, BM25 search returns relevant results, delete removes from results.
5. **RRF fusion** — given two ranked lists (IDs, scores), produce correctly merged and re-ranked list. Edge cases: empty lists, duplicate IDs across lists, ties.
6. **File watcher** — given FS event sequence, verify correct files enqueued. Debouncing, directory recursion, file type filtering (code + docs only, skip binary files).
7. **HTTP API** — correct schema in responses, auth headers enforced, write-then-retrieve finds the entry, session_id scoping separates episodic from persistent.

### Test Approach

Storage adapters: unit tests with mocked underlying store, integration tests against real Qdrant (docker) and real Tantivy instance. Chunker: pure unit tests (no I/O). RRF: pure unit tests. HTTP API: integration tests against the running binary.

## Out of Scope

- Cross-encoder reranking (RRF only in Phase 1)
- System memory layer (shared across users, Phase 2+)
- Procedural memory / how-to knowledge stores
- LLM call batching and caching (cost control features, deferred)
- Native FUSE mount (replaced by OS FS event APIs — cross-platform, no kernel extension)
- Hard delete (TTL only)
- Network-accessible Qdrant or object store backends beyond deployment config
- File-level permissions or signed URLs (beyond user_id filter)
- The `llm/` and `multiTenant/` modules from the original AGENTS.md plan (not yet needed)
- Document parsing beyond plain text (PDF, Word, etc. — plain text files only in Phase 1)

## Further Notes

**Tantivy disk space**: TTL expiry is logical — expired chunks stop matching queries but disk space is not reclaimed. A periodic full index rebuild (recreate from Qdrant source of truth) will be needed for storage cleanup. This is an operational task, not a user-facing feature.

**Chunk ID alignment invariant**: Qdrant point ID = Tantivy doc ID = `file_uuid + version`. The reconciliation job must verify and repair this invariant on each run.

**Session store**: in-memory `HashMap<session_id, created_at>` initially. If persistence across restarts is needed, a lightweight SQLite table can replace it.

**Config format**: TOML. Global at `~/.ragfs/config.toml`, project override at `.ragfs.toml`.