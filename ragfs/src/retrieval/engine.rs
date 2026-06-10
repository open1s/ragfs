use crate::retrieval::rrf::{rrf_fusion, FusedResult};
use ragfs_core::{Result, SearchFilter, Storage};
use std::sync::Arc;

#[derive(Clone)]
pub struct RetrievalEngine {
    dense: Arc<dyn Storage>,
    sparse: Arc<dyn Storage>,
}

impl RetrievalEngine {
    pub fn new(
        dense: Arc<dyn Storage>,
        sparse: Arc<dyn Storage>,
    ) -> Self {
        Self { dense, sparse }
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

        let (dense_results, sparse_results) = tokio::join!(
            self.dense.search_dense(query_vector, &filter_for_dense, limit),
            self.sparse.search_bm25(query_text, &filter_for_dense, limit),
        );

        let dense = dense_results?;
        let sparse = sparse_results?;

        let fused = rrf_fusion(&dense, &sparse, 60);

        let session_filtered: Vec<FusedResult> = if let Some(sid) = session_id {
            fused
                .into_iter()
                .filter(|r| {
                    r.session_id.as_deref() == Some(sid)
                        || r.session_id.is_none()
                })
                .collect()
        } else {
            fused
        };

        Ok(session_filtered.into_iter().take(limit).collect())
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

        let (dense, sparse) = tokio::join!(
            self.dense.search_dense(query_vector, &filter_with_session, limit),
            self.sparse.search_bm25(query_text, &filter_with_session, limit),
        );

        let dense = dense?;
        let sparse = sparse?;

        Ok(rrf_fusion(&dense, &sparse, 60).into_iter().take(limit).collect())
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

        let (dense, sparse) = tokio::join!(
            self.dense.search_dense(query_vector, &persistent_filter, limit),
            self.sparse.search_bm25(query_text, &persistent_filter, limit),
        );

        let dense = dense?;
        let sparse = sparse?;

        Ok(rrf_fusion(&dense, &sparse, 60).into_iter().take(limit).collect())
    }
}
