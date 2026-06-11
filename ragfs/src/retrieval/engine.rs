use crate::retrieval::FusedResult;
use ragfs_core::{Result, SearchFilter, Storage};
use std::sync::Arc;
use tracing::warn;

#[derive(Clone)]
pub struct RetrievalEngine {
    dense: Arc<dyn Storage>,
}

impl RetrievalEngine {
    pub fn new(dense: Arc<dyn Storage>) -> Self {
        Self { dense }
    }

    pub async fn retrieve(
        &self,
        query_vector: &[f32],
        query_text: &str,
        filter: &SearchFilter,
        session_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<FusedResult>> {
        let mut filter_for_dense = filter.clone();
        filter_for_dense.expired = false;

        let is_zero_vector = query_vector.iter().all(|&v| v == 0.0);

        let dense = if is_zero_vector {
            vec![]
        } else {
            match self.dense.search_dense(query_vector, &filter_for_dense, limit).await {
                Ok(r) => r,
                Err(e) => {
                    warn!("dense search failed: {e}");
                    vec![]
                }
            }
        };

        let content_results = if dense.is_empty() {
            let bm25_results = self.dense.search_bm25(query_text, &filter_for_dense, limit).await.unwrap_or_default();
            bm25_results
                .into_iter()
                .map(|r| ragfs_core::SearchResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    file_path: r.file_path,
                    score: r.score,
                    session_id: None,
                    tags: r.tags,
                })
                .collect()
        } else {
            vec![]
        };

        let combined = if !dense.is_empty() { dense } else { content_results };

        if combined.is_empty() {
            return Ok(vec![]);
        }

        let session_filtered: Vec<FusedResult> = if let Some(sid) = session_id {
            combined
                .into_iter()
                .filter(|r| r.session_id.as_deref() == Some(sid) || r.session_id.is_none())
                .map(|r| FusedResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    file_path: r.file_path,
                    score: r.score,
                    session_id: r.session_id,
                    tags: r.tags,
                })
                .collect()
        } else {
            combined
                .into_iter()
                .map(|r| FusedResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    file_path: r.file_path,
                    score: r.score,
                    session_id: r.session_id,
                    tags: r.tags,
                })
                .collect()
        };

        let results: Vec<FusedResult> = session_filtered.into_iter().take(limit).collect();

        Ok(results)
    }

    pub async fn retrieve_session_only(
        &self,
        query_vector: &[f32],
        query_text: &str,
        filter: &SearchFilter,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<FusedResult>> {
        let mut filter_with_session = filter.clone();
        filter_with_session.session_id = Some(session_id.to_string());
        filter_with_session.expired = false;

        let is_zero_vector = query_vector.iter().all(|&v| v == 0.0);

        let dense = if is_zero_vector {
            vec![]
        } else {
            match self.dense.search_dense(query_vector, &filter_with_session, limit).await {
                Ok(r) => r,
                Err(e) => {
                    warn!("dense search failed: {e}");
                    vec![]
                }
            }
        };

        let content_results = if dense.is_empty() {
            let bm25_results = self.dense.search_bm25(query_text, &filter_with_session, limit).await.unwrap_or_default();
            bm25_results
                .into_iter()
                .map(|r| ragfs_core::SearchResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    file_path: r.file_path,
                    score: r.score,
                    session_id: None,
                    tags: r.tags,
                })
                .collect()
        } else {
            vec![]
        };

        let combined = if !dense.is_empty() { dense } else { content_results };

        Ok(combined
            .into_iter()
            .take(limit)
            .map(|r| FusedResult {
                chunk_id: r.chunk_id,
                content: r.content,
                file_path: r.file_path,
                score: r.score,
                session_id: r.session_id,
                tags: r.tags,
            })
            .collect())
    }

    pub async fn retrieve_persistent_only(
        &self,
        query_vector: &[f32],
        query_text: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> Result<Vec<FusedResult>> {
        let mut persistent_filter = filter.clone();
        persistent_filter.session_id = None;
        persistent_filter.expired = false;

        let is_zero_vector = query_vector.iter().all(|&v| v == 0.0);

        let dense = if is_zero_vector {
            vec![]
        } else {
            match self.dense.search_dense(query_vector, &persistent_filter, limit).await {
                Ok(r) => r,
                Err(e) => {
                    warn!("dense search failed: {e}");
                    vec![]
                }
            }
        };

        let content_results = if dense.is_empty() {
            let bm25_results = self.dense.search_bm25(query_text, &persistent_filter, limit).await.unwrap_or_default();
            bm25_results
                .into_iter()
                .map(|r| ragfs_core::SearchResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    file_path: r.file_path,
                    score: r.score,
                    session_id: None,
                    tags: r.tags,
                })
                .collect()
        } else {
            vec![]
        };

        let combined = if !dense.is_empty() { dense } else { content_results };

        Ok(combined
            .into_iter()
            .take(limit)
            .map(|r| FusedResult {
                chunk_id: r.chunk_id,
                content: r.content,
                file_path: r.file_path,
                score: r.score,
                session_id: r.session_id,
                tags: r.tags,
            })
            .collect())
    }
}