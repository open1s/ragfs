use crate::retrieval::{rrf_fusion, FusedResult};
use ragfs_core::{Result, SearchFilter, Storage};
use std::sync::Arc;
use tracing::warn;

#[derive(Clone)]
pub struct RetrievalEngine {
    dense: Arc<dyn Storage>,
    sparse: Arc<dyn Storage>,
}

impl RetrievalEngine {
    pub fn new(dense: Arc<dyn Storage>, sparse: Arc<dyn Storage>) -> Self {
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

        let dense = match self
            .dense
            .search_dense(query_vector, &filter_for_dense, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("dense search failed: {e}");
                vec![]
            }
        };

        let sparse = match self
            .sparse
            .search_bm25(query_text, &filter_for_dense, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("bm25 search failed: {e}");
                vec![]
            }
        };

        let fused = rrf_fusion(&dense, &sparse, 60);
        if fused.is_empty() {
            return Ok(vec![]);
        }

        // AND semantics: every whitespace-split term of the user query must appear
        // in the candidate's content. BM25 already enforces this via tantivy, but
        // dense ANN can contribute candidates where content is only semantically
        // close — drop those that lack a literal term.
        let fused = enforce_and(&fused, query_text);

        let session_filtered: Vec<FusedResult> = if let Some(sid) = session_id {
            fused
                .into_iter()
                .filter(|r| r.session_id.as_deref() == Some(sid) || r.session_id.is_none())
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

        let dense = match self
            .dense
            .search_dense(query_vector, &filter_with_session, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("dense search failed: {e}");
                vec![]
            }
        };

        let sparse = match self
            .sparse
            .search_bm25(query_text, &filter_with_session, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("bm25 search failed: {e}");
                vec![]
            }
        };

        let fused = rrf_fusion(&dense, &sparse, 60);
        let fused = enforce_and(&fused, query_text);
        Ok(fused.into_iter().take(limit).collect())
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

        let dense = match self
            .dense
            .search_dense(query_vector, &persistent_filter, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("dense search failed: {e}");
                vec![]
            }
        };

        let sparse = match self
            .sparse
            .search_bm25(query_text, &persistent_filter, limit)
            .await
        {
            Ok(r) => r,
            Err(e) => {
                warn!("bm25 search failed: {e}");
                vec![]
            }
        };

        let fused = rrf_fusion(&dense, &sparse, 60);
        let fused = enforce_and(&fused, query_text);
        Ok(fused.into_iter().take(limit).collect())
    }
}

fn enforce_and(results: &[FusedResult], query_text: &str) -> Vec<FusedResult> {
    let required: Vec<String> = meaningful_terms(query_text);
    if required.is_empty() {
        return results.to_vec();
    }
    results
        .iter()
        .filter(|r| has_all_terms(&r.content, &required))
        .cloned()
        .collect()
}

/// Tokens of the query that should be required for AND matching.
///
/// Drops short tokens (≤2 chars) and common English stopwords so that
/// natural-language phrases like "All comments are subject to release under
/// the Freedom" reduce to the discriminating terms: "comments", "subject",
/// "release", "freedom".
fn meaningful_terms(query_text: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
        "had", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
        "were", "will", "with", "under", "over", "all", "any", "so", "if", "not", "no", "do",
        "does", "did", "into", "than", "then", "they", "their", "them", "we", "us", "our", "you",
        "your", "i", "me", "my", "he", "she", "his", "her",
    ];
    query_text
        .to_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| w.len() > 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn has_all_terms(content: &str, required: &[String]) -> bool {
    let content_lower = content.to_lowercase();
    required.iter().all(|t| content_lower.contains(t.as_str()))
}
