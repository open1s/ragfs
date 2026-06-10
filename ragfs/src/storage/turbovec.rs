use async_trait::async_trait;
use ragfs_core::{
    Bm25Result, Chunk, ChunkId, ChunkMetadata, RagfsError as Error, Result, SearchFilter,
    SearchResult, Storage,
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
    timestamp: i64,
    expires_at: i64,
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
        self.path = Some(path);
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

    pub fn save(&self) -> Result<()> {
        if let Some(path) = &self.path {
            let index = self.index.read().map_err(|e| {
                Error::Storage(format!("turbovec lock error: {e}"))
            })?;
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
            if data.expires_at < now {
                return false;
            }
        }

        true
    }
}

#[async_trait]
impl Storage for TurboVecStorage {
    async fn upsert_chunk(&self, chunk: &Chunk, vector: &[f32]) -> Result<()> {
        let id = chunk_id_to_u64(&chunk.id);

        let mut index = self.index.write().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;
        let mut chunks = self.chunks.write().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;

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
                timestamp: chunk.metadata.timestamp,
                expires_at: chunk.metadata.expires_at,
            },
        );

        Ok(())
    }

    async fn delete_chunk(&self, chunk_id: &ChunkId) -> Result<()> {
        let id = chunk_id_to_u64(chunk_id);

        let mut index = self.index.write().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;
        let mut chunks = self.chunks.write().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;

        index.remove(id);
        chunks.remove(&id);

        Ok(())
    }

    async fn get_chunk(&self, chunk_id: &ChunkId) -> Result<Option<Chunk>> {
        let id = chunk_id_to_u64(chunk_id);

        let chunks = self.chunks.read().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;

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
                        memory_type: None,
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
        let index = self.index.read().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;
        let chunks = self.chunks.read().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;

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
                });
            }
        }

        results.truncate(limit);
        Ok(results)
    }

    async fn search_bm25(
        &self,
        _query: &str,
        _filter: &SearchFilter,
        _limit: usize,
    ) -> Result<Vec<Bm25Result>> {
        Ok(vec![])
    }

    async fn upsert_chunk_metadata(&self, _metadata: &ChunkMetadata) -> Result<()> {
        Ok(())
    }

    async fn reconcile_chunk(&self, chunk: &Chunk) -> Result<bool> {
        let id = chunk_id_to_u64(&chunk.id);
        let chunks = self.chunks.read().map_err(|e| {
            Error::Storage(format!("turbovec lock error: {e}"))
        })?;
        Ok(chunks.contains_key(&id))
    }
}
