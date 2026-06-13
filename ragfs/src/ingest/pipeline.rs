use crate::config::Config;
use crate::ingest::chunker::semantic_chunk;
use crate::ingest::extractor::extract_text_from_bytes;
use crate::ingest::watcher::scan_existing_files;
use crate::storage::{TantivyStorage, TurboVecStorage};
use ragfs_core::chunk::{ChunkId, ChunkMetadata};
use ragfs_core::{Chunk, Embedder, Result as RagfsResult, SearchFilter, Storage as _};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, error, info};
use uuid::Uuid;

pub struct IngestPipeline {
    pub dense: Arc<TurboVecStorage>,
    pub sparse: Arc<TantivyStorage>,
    pub embedder: Arc<dyn Embedder>,
    pub config: Arc<Config>,
    pending_writes: Arc<RwLock<HashMap<String, Chunk>>>,
}

impl IngestPipeline {
    pub fn new(
        dense: Arc<TurboVecStorage>,
        sparse: Arc<TantivyStorage>,
        embedder: Arc<dyn Embedder>,
        config: Arc<Config>,
    ) -> Self {
        Self {
            dense,
            sparse,
            embedder,
            config,
            pending_writes: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// After both stores are loaded from disk, walk tantivy to rebuild
    /// turbovec's `chunks: HashMap<u64, ChunkData>`. Without this step,
    /// dense search silently returns empty because `apply_filter` needs the
    /// metadata side-table to assemble SearchResult.
    ///
    /// Vectors are re-embedded from `chunk.content` via the active embedder,
    /// then re-added into turbovec's `IdMapIndex`. This costs a fresh openai
    /// round-trip on every startup, but it makes the daemon crash-survivable
    /// (SIGKILL between writes no longer permanently drops dense recall).
    ///
    /// Idempotent — repeated calls over-import the same data, but the
    /// HashMap is keyed on `chunk_id_to_u64` so the second write is a no-op.
    pub async fn rehydrate_dense_from_sparse(&self, limit: usize) -> RagfsResult<usize> {
        let chunks = self.sparse.rehydrate_read_all(limit).await?;
        if chunks.is_empty() {
            return Ok(0);
        }

        let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
        let vectors = self
            .embedder
            .embed_batch(texts)
            .await
            .map_err(|e| ragfs_core::RagfsError::Embedding(format!("rehydrate embed: {e}")))?;

        let items: Vec<_> = chunks.into_iter().zip(vectors.into_iter()).collect();

        let count = items.len();
        for (chunk, vector) in &items {
            self.dense
                .upsert_chunk(chunk, vector)
                .await
                .map_err(|e| ragfs_core::RagfsError::Storage(format!("rehydrate upsert: {e}")))?;
        }

        info!("rehydrated {count} chunks (re-embedded)");
        Ok(count)
    }

    pub async fn ingest_file(&self, path: &PathBuf, user_id: &str) -> RagfsResult<Vec<ChunkId>> {
        let path_str = path.to_string_lossy().to_string();

        let current_mtime = match tokio::fs::metadata(path).await {
            Ok(m) => m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
            Err(_) => None,
        };

        if let Some(current) = current_mtime {
            if let Ok(Some(stored_mtime)) = self.dense.get_file_mtime(&path_str).await {
                if current == stored_mtime {
                    debug!("skipping unchanged file {:?} (mtime={})", path, current);
                    return Ok(vec![]);
                }
            }
        }

        let deleted_dense = self
            .dense
            .delete_file_chunks_by_path(&path_str)
            .await
            .unwrap_or(0);
        let deleted_sparse = self
            .sparse
            .delete_file_chunks_by_path(&path_str)
            .await
            .unwrap_or(0);
        if deleted_dense > 0 || deleted_sparse > 0 {
            info!(
                "deleted {} dense + {} sparse chunks before re-ingesting {:?}",
                deleted_dense, deleted_sparse, path
            );
        }

        let content = match tokio::fs::read(path).await {
            Ok(b) => b,
            Err(e) => {
                error!("failed to read file {:?}: {}", path, e);
                return Ok(vec![]);
            }
        };

        let content_str = match tokio::task::spawn_blocking({
            let path = path.clone();
            move || extract_text_from_bytes(&path, &content)
        })
        .await
        {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => {
                error!("failed to extract text from {:?}: {}", path, e);
                return Ok(vec![]);
            }
            Err(e) => {
                error!("extraction task panicked for {:?}: {}", path, e);
                return Ok(vec![]);
            }
        };

        let file_uuid = Uuid::new_v4();
        let chunks = semantic_chunk(&content_str, 512);
        let chunk_count = chunks.len();
        info!(
            "ingest_file {:?}: {} chars, {} chunks",
            path,
            content_str.len(),
            chunk_count
        );

        let mut chunk_ids = Vec::with_capacity(chunk_count);

        let current_mtime_for_meta = current_mtime;

        // Build all chunk structs first
        let mut chunk_metas: Vec<(Chunk, String)> = Vec::with_capacity(chunk_count);
        for (i, chunk_text) in chunks.iter().enumerate() {
            debug!("  chunk[{}]: {:.80}", i, chunk_text);
            let metadata = ChunkMetadata::new(
                self.config.tenant_id.clone(),
                user_id.to_string(),
                path.to_string_lossy().to_string(),
                None,
                self.config.ttl_seconds,
            )
            .with_file_mtime(current_mtime_for_meta.unwrap_or(0));
            let chunk = Chunk::new(file_uuid, i as u32, chunk_text.clone(), metadata);
            chunk_metas.push((chunk, chunk_text.clone()));
        }

        let texts: Vec<String> = chunk_metas.iter().map(|(_, t)| t.clone()).collect();
        let vectors = self.embedder.embed_batch(texts).await.ok();

        for (i, (chunk, _)) in chunk_metas.into_iter().enumerate() {
            let mut errors = Vec::new();

            let dense_vec = vectors
                .as_ref()
                .map(|v| &v[i])
                .cloned()
                .unwrap_or_else(|| vec![0.0; self.config.vector_dimension]);
            if let Err(e) = self.dense.upsert_chunk(&chunk, &dense_vec).await {
                error!("turbovec upsert failed for {:?}: {}", path, e);
                errors.push(e);
            }

            if let Err(e) = self.sparse.upsert_chunk(&chunk, &dense_vec).await {
                error!("tantivy upsert failed for {:?}: {}", path, e);
                errors.push(e);
            }

            if errors.is_empty() {
                chunk_ids.push(chunk.id);
            } else {
                let mut pending = self.pending_writes.write().await;
                pending.insert(chunk.id.to_string(), chunk);
            }
        }

        info!(
            "ingested {} chunks from {:?} (file_uuid={})",
            chunk_ids.len(),
            path,
            file_uuid
        );

        Ok(chunk_ids)
    }

    pub async fn delete_file_chunks(&self, path: &str, user_id: &str) -> RagfsResult<usize> {
        let filter = SearchFilter {
            tenant_id: self.config.tenant_id.clone(),
            user_id: user_id.to_string(),
            session_id: None,
            expired: true,
        };
        let dense_count = self
            .dense
            .delete_file_chunks(path, &filter)
            .await
            .unwrap_or(0);
        let sparse_count = self
            .sparse
            .delete_file_chunks(path, &filter)
            .await
            .unwrap_or(0);
        let total = dense_count.max(sparse_count);
        if total > 0 {
            info!("deleted {dense_count} dense + {sparse_count} sparse chunks for path {path}");
        }
        Ok(total)
    }

    /// Retry pending writes: check dense store, re-embed + re-write if missing.
    /// Returns number of chunks successfully written.
    pub async fn run_reconciliation(&self) -> RagfsResult<usize> {
        let pending = {
            let p = self.pending_writes.read().await;
            p.clone()
        };

        let mut fixed = 0;
        for (chunk_id_str, chunk) in pending {
            let dense_ok = self.dense.reconcile_chunk(&chunk).await.unwrap_or(false);
            let sparse_ok = self.sparse.reconcile_chunk(&chunk).await.unwrap_or(false);

            if !dense_ok || !sparse_ok {
                let vector = self
                    .embedder
                    .embed(&chunk.content)
                    .await
                    .unwrap_or_else(|_| vec![0.0; self.config.vector_dimension]);

                if !dense_ok {
                    if let Err(e) = self.dense.upsert_chunk(&chunk, &vector).await {
                        error!("reconciliation: dense upsert failed for {chunk_id_str}: {e}");
                        continue;
                    }
                }
                if !sparse_ok {
                    if let Err(e) = self.sparse.upsert_chunk(&chunk, &vector).await {
                        error!("reconciliation: tantivy upsert failed for {chunk_id_str}: {e}");
                        continue;
                    }
                }
            }

            self.pending_writes.write().await.remove(&chunk_id_str);
            fixed += 1;
        }

        Ok(fixed)
    }

    /// Spawn a background task that runs reconciliation on a fixed interval.
    pub fn start_reconciliation_loop(self: &Arc<Self>) {
        let interval = self.config.reconciliation_interval_secs;
        let pipeline = self.clone();

        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(interval)).await;
                info!("reconciliation: starting cycle");
                match pipeline.run_reconciliation().await {
                    Ok(fixed) => {
                        if fixed > 0 {
                            info!("reconciliation: fixed {fixed} pending writes");
                        }
                    }
                    Err(e) => error!("reconciliation: cycle failed: {e}"),
                }
            }
        });
    }

    /// Spawn a background task that flushes the turbovec index to disk on a
    /// fixed interval. Bounds the data-loss window during SIGKILL — without
    /// this, a crash between writes loses all in-memory dense vectors.
    pub fn start_dense_flush_loop(self: &Arc<Self>) {
        let interval = self.config.reconciliation_interval_secs;
        let pipeline = self.clone();

        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(interval)).await;
                let dense = pipeline.dense.clone();
                let result = tokio::task::spawn_blocking(move || dense.flush()).await;
                match result {
                    Ok(Ok(())) => {
                        info!("dense flush: ok");
                    }
                    Ok(Err(e)) => {
                        error!("dense flush failed: {e}");
                    }
                    Err(e) => {
                        error!("dense flush task panicked: {e}");
                    }
                }
            }
        });
    }

    pub async fn backfill(&self, paths: Vec<PathBuf>) -> RagfsResult<()> {
        info!("starting backfill for {} paths", paths.len());

        let files = scan_existing_files(&paths).await;
        info!("found {} existing files to backfill", files.len());

        let mut sorted_files: Vec<_> = files
            .into_iter()
            .filter_map(|p| p.metadata().ok().map(|m| (m.modified().ok(), p)))
            .collect();

        sorted_files.sort_by(|a, b| b.0.cmp(&a.0));

        let (recent, rest): (Vec<_>, Vec<_>) =
            sorted_files.into_iter().map(|(_, p)| p).partition(|p| {
                p.metadata()
                    .map(|m| {
                        m.modified()
                            .map(|t| {
                                t.elapsed()
                                    .map(|d| d.as_secs() < 86400 * 7)
                                    .unwrap_or(false)
                            })
                            .unwrap_or(false)
                    })
                    .unwrap_or(false)
            });

        let recent_count = recent.len();
        let rest_count = rest.len();
        let user_id = &self.config.user_id;
        for path in recent {
            let _ = self.ingest_file(&path, user_id).await;
        }

        for path in rest {
            let _ = self.ingest_file(&path, user_id).await;
        }

        info!(
            "backfill complete: {} recent, {} deferred",
            recent_count, rest_count
        );
        Ok(())
    }
}
