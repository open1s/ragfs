# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2025-06-11

### Added

- **Core domain** — `Chunk`, `ChunkId`, `ChunkMetadata`, `MemoryType`, `SearchFilter`, `SearchResult`, `Bm25Result` in `ragfs-core`
- **Vector storage** — `TurboVecStorage`: in-process quantized vector index with `IdMapIndex`, side-table `HashMap`, tag/session/tenant filtering, `list_chunks` with pagination, `delete_file_chunks`
- **Sparse storage** — `TantivyStorage`: BM25 index with stored fields for `tags`, `memory_type`, `session_id`; `delete_file_chunks` via `BooleanQuery`; `compact()` method
- **Embedding** — `ApiEmbedder` (OpenAI-compatible `/v1/embeddings` via reqwest), `EmbeddingCache` (FIFO bounded, wraps `Arc<dyn Embedder>`)
- **Ingest pipeline** — Semantic chunker, file watcher (notify 8), backfill scan, debouncing (500ms coalesce), inline batch embedding, background `BatchEmbedder`, reconciliation loop
- **Hybrid search** — `RetrievalEngine` with RRF fusion (dense + sparse), session-based filtering
- **HTTP API** (axum 0.8) — `POST /retrieve`, `POST /memory`, `GET /memory/{chunk_id}`, `GET /memory`, `DELETE /memory/{chunk_id}`, `GET /schema`, `GET /health`
- **Auth** — `X-User-Id` + `X-Tenant-Id` via `FromRequestParts`, optional `X-Api-Key` middleware
- **Rate limiting** — Per-tenant sliding window (`RateLimiter`), request/error counters (`Metrics`)
- **Configuration** — Layered config: built-in defaults → `~/.config/ragfs/config.toml` → `RAGFS_CONFIG` env var → `.ragfs.toml` project override (field-level merge)
- **Graceful shutdown** — SIGINT/SIGTERM → flush TurboVec, compact Tantivy
- **CLI mode** — `ragfs query/write/get/list/delete` against a running daemon (clap-based, env-var configurable)
- **Docker support** — Multi-stage `Dockerfile`, `docker-compose.yml`, `.dockerignore`
- **CI pipeline** — GitHub Actions (fmt + clippy + test + release build)
- **Developer workflow** — `justfile` (test, lint, fmt, build, run, doc, clean, docker-*)
- **Documentation** — `README.md` with quickstart, API reference, config guide, architecture overview

### Tests

- 31 unit/integration tests in `ragfs/src/api/mod.rs`
- 7 E2E tests in `ragfs/tests/e2e.rs` (full lifecycle, tenant isolation, concurrency, pagination, session filtering)
