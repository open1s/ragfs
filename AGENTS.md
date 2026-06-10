# AGENTS.md

## SOUL
- Always load ~/.bos/skills/SOUL.md


## Project Overview

**ragfs** — Rust-first memory RAG framework. Core goals:
- Automatic file ingestion (FS mount)
- Long-term memory for users and system
- Stable retrieval quality (hybrid search + reranking)
- Controllable costs (embedding + LLM)
- Scalable multi-tenant, multi-datasource architecture

## Architecture Direction

- **Rust-first**: All core logic in Rust. No Python in the hot path.
- **Extensible**: Multi-tenant, multi-datasource design from the start.
- **Storage**: Embeddings in a vector DB (e.g., Qdrant, Milvus, pgvector). Raw docs in object store or FS.
- **Retrieval**: Hybrid search (dense + sparse) + cross-encoder reranking.
- **Cost control**: Embedding quantization, batch embedding, LLM call batching with caching.
- **Memory layers**: User memory, system memory, episodic + semantic + procedural separation.

## Developer Commands

```bash
cargo build
cargo run
cargo test
cargo clippy -- -D warnings   # lint
cargo fmt -- --check           # format check
```

## Code Organization (planned)

```
src/
  main.rs
  ingest/      # file mounting, chunking, embedding
  memory/      # user/system memory stores
  retrieval/   # hybrid search, reranking
  llm/         # LLM integration, prompting
  storage/     # vector DB, doc store adapters
  multiTenant/ # tenant isolation, routing
```

## Notes

- `edition = "2024"` in Cargo.toml (unstable Rust edition — requires nightly or very recent stable)
- No CI, no pre-commit, no lockfile yet — this is an early-stage project
- Start from `src/main.rs` as entrypoint