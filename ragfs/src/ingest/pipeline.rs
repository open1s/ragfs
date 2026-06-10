use crate::config::Config;
use crate::embedder::ApiEmbedder;
use crate::ingest::chunker::semantic_chunk;
use crate::ingest::watcher::scan_existing_files;
use crate::storage::{TantivyStorage, TurboVecStorage};
use ragfs_core::chunk::{ChunkId, ChunkMetadata};
use ragfs_core::{Chunk, Result as RagfsResult, Embedder as _, Storage as _};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{error, info};
use uuid::Uuid;

pub struct IngestPipeline {
    pub dense: Arc<TurboVecStorage>,
    pub sparse: Arc<TantivyStorage>,
    embedder: Arc<ApiEmbedder>,
    config: Arc<Config>,
    pending_writes: Arc<RwLock<HashMap<String, Chunk>>>,
}

impl IngestPipeline {
    pub fn new(
        dense: Arc<TurboVecStorage>,
        sparse: Arc<TantivyStorage>,
        embedder: Arc<ApiEmbedder>,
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

    pub async fn ingest_file(&self, path: &PathBuf, user_id: &str) -> RagfsResult<Vec<ChunkId>> {
        let content = match tokio::fs::read_to_string(path).await {
            Ok(c) => c,
            Err(e) => {
                error!("failed to read file {:?}: {}", path, e);
                return Ok(vec![]);
            }
        };

        let file_uuid = Uuid::new_v4();
        let chunks = semantic_chunk(&content, 512);
        let chunk_count = chunks.len();
        let mut chunk_ids = Vec::with_capacity(chunk_count);

        // Build all chunk structs first
        let mut chunk_metas: Vec<(Chunk, String)> = Vec::with_capacity(chunk_count);
        for (i, chunk_text) in chunks.iter().enumerate() {
            let metadata = ChunkMetadata::new(
                self.config.tenant_id.clone(),
                user_id.to_string(),
                path.to_string_lossy().to_string(),
                None,
                self.config.ttl_seconds,
            );
            let chunk = Chunk::new(file_uuid, i as u32, chunk_text.clone(), metadata);
            chunk_metas.push((chunk, chunk_text.clone()));
        }

        // Batch-embed all chunk texts in a single API call
        let texts: Vec<String> = chunk_metas.iter().map(|(_, t)| t.clone()).collect();
        let vectors = self
            .embedder
            .embed_batch(texts)
            .await
            .unwrap_or_else(|e| {
                error!("batch embedding failed for {:?}: {}", path, e);
                vec![vec![0.0; self.config.vector_dimension]; chunk_count]
            });

        for ((chunk, _), vector) in chunk_metas.into_iter().zip(vectors.into_iter()) {
            let mut errors = Vec::new();

            if let Err(e) = self.dense.upsert_chunk(&chunk, &vector).await {
                error!("turbovec upsert failed for {:?}: {}", path, e);
                errors.push(e);
            }

            if let Err(e) = self.sparse.upsert_chunk(&chunk, &vector).await {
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

    pub async fn delete_file_chunks(&self, _path: &str) -> RagfsResult<()> {
        self.dense.delete_chunk(&ChunkId::initial(Uuid::nil())).await?;
        Ok(())
    }

    /// Retry pending writes: check both stores, re-embed + re-write if either is missing.
    /// Returns number of chunks successfully written to both stores.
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

                let mut retry_ok = true;

                if !dense_ok {
                    if let Err(e) = self.dense.upsert_chunk(&chunk, &vector).await {
                        error!("reconciliation: dense upsert failed for {chunk_id_str}: {e}");
                        retry_ok = false;
                    }
                }

                if !sparse_ok {
                    if let Err(e) = self.sparse.upsert_chunk(&chunk, &vector).await {
                        error!("reconciliation: sparse upsert failed for {chunk_id_str}: {e}");
                        retry_ok = false;
                    }
                }

                if !retry_ok {
                    continue;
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

    pub async fn backfill(&self, paths: Vec<PathBuf>) -> RagfsResult<()> {
        info!("starting backfill for {} paths", paths.len());

        let files = scan_existing_files(&paths).await;
        info!("found {} existing files to backfill", files.len());

        let mut sorted_files: Vec<_> = files
            .into_iter()
            .filter_map(|p| {
                p.metadata()
                    .ok()
                    .map(|m| (m.modified().ok(), p))
            })
            .collect();

        sorted_files.sort_by(|a, b| b.0.cmp(&a.0));

        let (recent, rest): (Vec<_>, Vec<_>) = sorted_files
            .into_iter()
            .map(|(_, p)| p)
            .partition(|p| {
                p.metadata()
                    .map(|m| {
                        m.modified()
                            .map(|t| {
                                t.elapsed().map(|d| d.as_secs() < 86400 * 7).unwrap_or(false)
                            })
                            .unwrap_or(false)
                    })
                    .unwrap_or(false)
            });

        let recent_count = recent.len();
        let rest_count = rest.len();
        for path in recent {
            let user_id = "backfill";
            let _ = self.ingest_file(&path, user_id).await;
        }

        for path in rest {
            let user_id = "backfill";
            let _ = self.ingest_file(&path, user_id).await;
        }

        info!("backfill complete: {} recent, {} deferred", recent_count, rest_count);
        Ok(())
    }
}