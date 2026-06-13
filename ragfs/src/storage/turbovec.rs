use async_trait::async_trait;
use ragfs_core::{
    Bm25Result, Chunk, ChunkId, ChunkMetadata, MemoryType, RagfsError as Error, Result,
    SearchFilter, SearchResult, Storage,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::RwLock;
use turbovec::IdMapIndex;

#[derive(Clone)]
struct ChunkData {
    chunk_id: String,
    content: String,
    file_path: String,
    tenant_id: String,
    user_id: String,
    session_id: Option<String>,
    memory_type: Option<MemoryType>,
    timestamp: i64,
    expires_at: i64,
    tags: Vec<String>,
    file_mtime: Option<u64>,
}

fn chunk_id_to_u64(id: &ChunkId) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    id.to_string().hash(&mut hasher);
    hasher.finish()
}

pub struct TurboVecStorage {
    index: RwLock<IdMapIndex>,
    chunks: RwLock<HashMap<u64, ChunkData>>,
    #[allow(dead_code)]
    dim: usize,
    path: Option<PathBuf>,
}

impl TurboVecStorage {
    pub fn new(dim: usize, bit_width: usize) -> Result<Self> {
        let index = IdMapIndex::new(dim, bit_width)
            .map_err(|e| Error::Storage(format!("failed to create turbovec index: {e}")))?;
        Ok(Self {
            index: RwLock::new(index),
            chunks: RwLock::new(HashMap::new()),
            dim,
            path: None,
        })
    }

    pub fn with_path(mut self, path: PathBuf) -> Self {
        let clean_path: PathBuf = {
            let s = path.to_string_lossy();
            if s.ends_with('/') {
                PathBuf::from(s.trim_end_matches('/'))
            } else {
                path.clone()
            }
        };
        self.path = Some(clean_path);
        self
    }

    pub fn load(path: &PathBuf) -> Result<Self> {
        let index = IdMapIndex::load(path)
            .map_err(|e| Error::Storage(format!("failed to load turbovec index: {e}")))?;
        let dim = index.dim();
        Ok(Self {
            index: RwLock::new(index),
            chunks: RwLock::new(HashMap::new()),
            dim,
            path: Some(path.clone()),
        })
    }

    pub fn flush(&self) -> Result<()> {
        self.save()
    }

    /// Rehydrate the in-memory `chunks: HashMap<u64, ChunkData>` from a list of
    /// `(Chunk, raw vector)`. Used after `load()` to rebuild metadata side-tables
    /// that don't get serialized into the binary `.tvim` file. Pairs with
    /// tantivy as the source of truth for `content`, `metadata`, etc.
    ///
    /// Vectors are not re-added to the underlying `IdMapIndex` here — `IdMapIndex`
    /// owns its own load path that reconstructs the quantized codes from disk.
    /// This method only repopulates the `chunks` HashMap so `apply_filter` and
    /// dense search assemble `SearchResult`s correctly after restart.
    pub fn import_chunks(&self, items: Vec<(Chunk, Vec<f32>)>) -> Result<usize> {
        let _index = self
            .index
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let mut chunks = self
            .chunks
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let mut imported = 0;
        for (chunk, _vector) in items {
            let id = chunk_id_to_u64(&chunk.id);
            chunks.insert(
                id,
                ChunkData {
                    chunk_id: chunk.id.to_string(),
                    content: chunk.content.clone(),
                    file_path: chunk.metadata.file_path.clone(),
                    tenant_id: chunk.metadata.tenant_id.clone(),
                    user_id: chunk.metadata.user_id.clone(),
                    session_id: chunk.metadata.session_id.clone(),
                    memory_type: chunk.metadata.memory_type,
                    timestamp: chunk.metadata.timestamp,
                    expires_at: chunk.metadata.expires_at,
                    tags: chunk.metadata.tags.clone(),
                    file_mtime: chunk.metadata.file_mtime,
                },
            );
            imported += 1;
        }
        Ok(imported)
    }

    pub fn save(&self) -> Result<()> {
        if let Some(path) = &self.path {
            let index = self
                .index
                .read()
                .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
            index
                .write(path)
                .map_err(|e| Error::Storage(format!("failed to save turbovec index: {e}")))?;
        }
        Ok(())
    }

    fn apply_filter(
        &self,
        chunks_map: &HashMap<u64, ChunkData>,
        filter: &SearchFilter,
        id: u64,
    ) -> bool {
        let data = match chunks_map.get(&id) {
            Some(d) => d,
            None => return false,
        };

        if data.tenant_id != filter.tenant_id || data.user_id != filter.user_id {
            return false;
        }

        if let Some(ref sid) = filter.session_id {
            if let Some(ref chunk_sid) = data.session_id {
                if chunk_sid != sid {
                    return false;
                }
            }
        }

        if !filter.expired {
            let now = chrono::Utc::now().timestamp();
            if data.expires_at <= now {
                return false;
            }
        }

        true
    }

    /// Delete all chunks for a file path regardless of tenant/user.
    pub(crate) async fn delete_file_chunks_by_path(&self, file_path: &str) -> Result<usize> {
        let mut index = self
            .index
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let mut chunks = self
            .chunks
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let to_remove: Vec<u64> = chunks
            .iter()
            .filter(|(_, data)| data.file_path == file_path)
            .map(|(id, _)| *id)
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            index.remove(id);
            chunks.remove(&id);
        }

        Ok(count)
    }
}

impl TurboVecStorage {
    /// Get the file_mtime stored for a file path (returns the latest mtime found).
    pub async fn get_file_mtime(&self, file_path: &str) -> Result<Option<u64>> {
        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let mut latest_mtime: Option<u64> = None;
        for data in chunks.values() {
            if data.file_path == file_path {
                if let Some(mtime) = data.file_mtime {
                    latest_mtime = Some(latest_mtime.map(|curr| curr.max(mtime)).unwrap_or(mtime));
                }
            }
        }

        Ok(latest_mtime)
    }
}

#[async_trait]
impl Storage for TurboVecStorage {
    async fn upsert_chunk(&self, chunk: &Chunk, vector: &[f32]) -> Result<()> {
        let id = chunk_id_to_u64(&chunk.id);

        let mut index = self
            .index
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let mut chunks = self
            .chunks
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        index.remove(id);
        index
            .add_with_ids(vector, &[id])
            .map_err(|e| Error::Storage(format!("turbovec add: {e}")))?;

        chunks.insert(
            id,
            ChunkData {
                chunk_id: chunk.id.to_string(),
                content: chunk.content.clone(),
                file_path: chunk.metadata.file_path.clone(),
                tenant_id: chunk.metadata.tenant_id.clone(),
                user_id: chunk.metadata.user_id.clone(),
                session_id: chunk.metadata.session_id.clone(),
                memory_type: chunk.metadata.memory_type,
                timestamp: chunk.metadata.timestamp,
                expires_at: chunk.metadata.expires_at,
                tags: chunk.metadata.tags.clone(),
                file_mtime: chunk.metadata.file_mtime,
            },
        );

        Ok(())
    }

    async fn delete_chunk(&self, chunk_id: &ChunkId) -> Result<()> {
        let id = chunk_id_to_u64(chunk_id);

        let mut index = self
            .index
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let mut chunks = self
            .chunks
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        index.remove(id);
        chunks.remove(&id);

        Ok(())
    }

    async fn get_chunk(&self, chunk_id: &ChunkId) -> Result<Option<Chunk>> {
        let id = chunk_id_to_u64(chunk_id);

        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        match chunks.get(&id) {
            Some(data) => {
                let parsed = ChunkId::from_str_opt(&data.chunk_id)
                    .ok_or_else(|| Error::Storage("invalid stored chunk_id".into()))?;
                Ok(Some(Chunk {
                    id: parsed,
                    content: data.content.clone(),
                    metadata: ChunkMetadata {
                        tenant_id: data.tenant_id.clone(),
                        user_id: data.user_id.clone(),
                        file_path: data.file_path.clone(),
                        timestamp: data.timestamp,
                        expires_at: data.expires_at,
                        session_id: data.session_id.clone(),
                        memory_type: data.memory_type,
                        tags: data.tags.clone(),
                        file_mtime: None,
                    },
                }))
            }
            None => Ok(None),
        }
    }

    async fn search_dense(
        &self,
        query: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        let index = self
            .index
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let total = index.len();
        if total == 0 {
            return Ok(vec![]);
        }

        let k = (limit * 5).min(total);
        let (scores, ids) = index.search(query, k);

        let mut results: Vec<SearchResult> = Vec::with_capacity(k);
        for i in 0..k {
            let id = ids[i];
            if !self.apply_filter(&chunks, filter, id) {
                continue;
            }
            if let Some(data) = chunks.get(&id) {
                results.push(SearchResult {
                    chunk_id: data.chunk_id.clone(),
                    content: data.content.clone(),
                    file_path: data.file_path.clone(),
                    score: scores[i],
                    session_id: data.session_id.clone(),
                    tags: data.tags.clone(),
                });
            }
        }

        results.truncate(limit);
        Ok(results)
    }

    async fn search_bm25(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> Result<Vec<Bm25Result>> {
        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let query_lower = query.to_lowercase();
        let query_terms: Vec<&str> = query_lower.split_whitespace().collect();

        if query_terms.is_empty() {
            return Ok(vec![]);
        }

        let now = chrono::Utc::now().timestamp();

        let mut scored: Vec<(f32, &ChunkData)> = chunks
            .values()
            .filter(|d| {
                if d.tenant_id != filter.tenant_id || d.user_id != filter.user_id {
                    return false;
                }
                if !filter.expired && d.expires_at <= now {
                    return false;
                }
                if let Some(ref sid) = filter.session_id {
                    if d.session_id.as_deref() != Some(sid) {
                        return false;
                    }
                }
                true
            })
            .filter_map(|d| {
                let content_lower = d.content.to_lowercase();
                let matches = query_terms
                    .iter()
                    .filter(|term| content_lower.contains(*term))
                    .count();
                if matches == query_terms.len() {
                    let score = matches as f32 * (1.0 + (d.content.len() as f32).log(10.0) * 0.1);
                    Some((score, d))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let results: Vec<Bm25Result> = scored
            .into_iter()
            .take(limit)
            .map(|(_, d)| Bm25Result {
                chunk_id: d.chunk_id.clone(),
                content: d.content.clone(),
                file_path: d.file_path.clone(),
                score: 1.0,
                tags: d.tags.clone(),
            })
            .collect();

        Ok(results)
    }

    async fn upsert_chunk_metadata(&self, _metadata: &ChunkMetadata) -> Result<()> {
        Ok(())
    }

    async fn reconcile_chunk(&self, chunk: &Chunk) -> Result<bool> {
        let id = chunk_id_to_u64(&chunk.id);
        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        Ok(chunks.contains_key(&id))
    }

    async fn list_chunks(
        &self,
        filter: &SearchFilter,
        tags: &[String],
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Chunk>> {
        let chunks = self
            .chunks
            .read()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let now = chrono::Utc::now().timestamp();
        let mut matched: Vec<&ChunkData> = chunks
            .values()
            .filter(|d| {
                if d.tenant_id != filter.tenant_id || d.user_id != filter.user_id {
                    return false;
                }
                if !filter.expired && d.expires_at <= now {
                    return false;
                }
                if let Some(ref sid) = filter.session_id {
                    if d.session_id.as_deref() != Some(sid) {
                        return false;
                    }
                }
                if !tags.is_empty() && !tags.iter().all(|t| d.tags.contains(t)) {
                    return false;
                }
                true
            })
            .collect();

        matched.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        let page: Vec<Chunk> = matched
            .into_iter()
            .skip(offset)
            .take(limit)
            .flat_map(|d| {
                let parsed = ChunkId::from_str_opt(&d.chunk_id)?;
                Some(Chunk {
                    id: parsed,
                    content: d.content.clone(),
                    metadata: ChunkMetadata {
                        tenant_id: d.tenant_id.clone(),
                        user_id: d.user_id.clone(),
                        file_path: d.file_path.clone(),
                        timestamp: d.timestamp,
                        expires_at: d.expires_at,
                        session_id: d.session_id.clone(),
                        memory_type: d.memory_type,
                        tags: d.tags.clone(),
                        file_mtime: None,
                    },
                })
            })
            .collect();

        Ok(page)
    }

    async fn delete_file_chunks(&self, file_path: &str, filter: &SearchFilter) -> Result<usize> {
        let mut index = self
            .index
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;
        let mut chunks = self
            .chunks
            .write()
            .map_err(|e| Error::Storage(format!("turbovec lock error: {e}")))?;

        let to_remove: Vec<u64> = chunks
            .iter()
            .filter(|(_, data)| {
                data.file_path == file_path
                    && data.tenant_id == filter.tenant_id
                    && data.user_id == filter.user_id
            })
            .map(|(id, _)| *id)
            .collect();

        let count = to_remove.len();
        for id in to_remove {
            index.remove(id);
            chunks.remove(&id);
        }

        Ok(count)
    }
}
