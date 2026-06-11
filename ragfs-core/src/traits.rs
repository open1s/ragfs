use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::chunk::{Chunk, ChunkId, ChunkMetadata};

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed(&self, text: &str) -> crate::Result<Vec<f32>>;
    async fn embed_batch(&self, texts: Vec<String>) -> crate::Result<Vec<Vec<f32>>>;
    fn dimension(&self) -> usize;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchFilter {
    pub tenant_id: String,
    pub user_id: String,
    pub session_id: Option<String>,
    pub expired: bool,
}

impl SearchFilter {
    pub fn new(tenant_id: String, user_id: String) -> Self {
        Self {
            tenant_id,
            user_id,
            session_id: None,
            expired: false,
        }
    }

    pub fn with_session(mut self, session_id: Option<String>) -> Self {
        self.session_id = session_id;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub score: f32,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25Result {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub score: f32,
    pub tags: Vec<String>,
}

#[async_trait]
pub trait Storage: Send + Sync {
    async fn upsert_chunk(&self, chunk: &Chunk, vector: &[f32]) -> crate::Result<()>;

    async fn delete_chunk(&self, chunk_id: &ChunkId) -> crate::Result<()>;

    async fn get_chunk(&self, chunk_id: &ChunkId) -> crate::Result<Option<Chunk>>;

    async fn search_dense(
        &self,
        query: &[f32],
        filter: &SearchFilter,
        limit: usize,
    ) -> crate::Result<Vec<SearchResult>>;

    async fn search_bm25(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> crate::Result<Vec<Bm25Result>>;

    async fn upsert_chunk_metadata(&self, metadata: &ChunkMetadata) -> crate::Result<()>;

    async fn reconcile_chunk(&self, chunk: &Chunk) -> crate::Result<bool>;

    async fn list_chunks(
        &self,
        filter: &SearchFilter,
        tags: &[String],
        limit: usize,
        offset: usize,
    ) -> crate::Result<Vec<Chunk>>;

    /// Delete all chunks belonging to a file path for the given tenant+user.
    /// Returns the number of deleted chunks.
    async fn delete_file_chunks(
        &self,
        file_path: &str,
        filter: &SearchFilter,
    ) -> crate::Result<usize>;
}
