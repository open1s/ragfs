use ragfs_core::{Bm25Result, SearchResult};

pub fn rrf_fusion(
    dense_results: &[SearchResult],
    sparse_results: &[Bm25Result],
    k: usize,
) -> Vec<FusedResult> {
    let k = k.max(1);

    let dense_map: std::collections::HashMap<_, _> = dense_results
        .iter()
        .enumerate()
        .map(|(rank, r)| (r.chunk_id.as_str(), (rank, r)))
        .collect();

    let sparse_map: std::collections::HashMap<_, _> = sparse_results
        .iter()
        .enumerate()
        .map(|(rank, r)| (r.chunk_id.as_str(), (rank, r)))
        .collect();

    let all_ids: std::collections::HashSet<_> = dense_map.keys().chain(sparse_map.keys()).collect();

    let mut scored: Vec<_> = all_ids
        .iter()
        .map(|id| {
            let id_str = *id;
            let dense_score = dense_map
                .get(id_str)
                .map(|(rank, _)| 1.0 / (k + rank + 1) as f32)
                .unwrap_or(0.0);
            let sparse_score = sparse_map
                .get(id_str)
                .map(|(rank, _)| 1.0 / (k + rank + 1) as f32)
                .unwrap_or(0.0);

            let dense_result = dense_map.get(id_str).map(|(_, r)| (*r).clone());
            let sparse_result = sparse_map.get(id_str).map(|(_, r)| (*r).clone());

            let content = dense_result
                .as_ref()
                .map(|r| r.content.clone())
                .or_else(|| sparse_result.as_ref().map(|r| r.content.clone()))
                .unwrap_or_default();

            let file_path = dense_result
                .as_ref()
                .map(|r| r.file_path.clone())
                .or_else(|| sparse_result.as_ref().map(|r| r.file_path.clone()))
                .unwrap_or_default();

            let session_id = dense_result.as_ref().and_then(|r| r.session_id.clone());

            let tags = dense_result
                .as_ref()
                .map(|r| r.tags.clone())
                .or_else(|| sparse_result.as_ref().map(|r| r.tags.clone()))
                .unwrap_or_default();

            FusedResult {
                chunk_id: id_str.to_string(),
                content,
                file_path,
                score: dense_score + sparse_score,
                session_id,
                tags,
            }
        })
        .collect();

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FusedResult {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub score: f32,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rrf_deduplication() {
        let dense = vec![
            SearchResult {
                chunk_id: "a:0".to_string(),
                content: "content a".to_string(),
                file_path: "/a".to_string(),
                score: 0.9,
                session_id: None,
                tags: vec![],
            },
            SearchResult {
                chunk_id: "b:0".to_string(),
                content: "content b".to_string(),
                file_path: "/b".to_string(),
                score: 0.8,
                session_id: None,
                tags: vec![],
            },
        ];
        let sparse = vec![Bm25Result {
            chunk_id: "a:0".to_string(),
            content: "content a".to_string(),
            file_path: "/a".to_string(),
            score: 0.7,
            tags: vec![],
        }];

        let fused = rrf_fusion(&dense, &sparse, 60);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].chunk_id, "a:0");
    }

    #[test]
    fn test_rrf_empty_inputs() {
        let dense: Vec<SearchResult> = vec![];
        let sparse: Vec<Bm25Result> = vec![];
        let fused = rrf_fusion(&dense, &sparse, 60);
        assert!(fused.is_empty());
    }

    #[test]
    fn test_rrf_dense_only() {
        let dense = vec![SearchResult {
            chunk_id: "a:0".to_string(),
            content: "content a".to_string(),
            file_path: "/a".to_string(),
            score: 0.9,
            session_id: None,
            tags: vec![],
        }];
        let sparse: Vec<Bm25Result> = vec![];
        let fused = rrf_fusion(&dense, &sparse, 60);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].chunk_id, "a:0");
    }

    #[test]
    fn test_rrf_sparse_only() {
        let dense: Vec<SearchResult> = vec![];
        let sparse = vec![Bm25Result {
            chunk_id: "b:0".to_string(),
            content: "content b".to_string(),
            file_path: "/b".to_string(),
            score: 0.7,
            tags: vec![],
        }];
        let fused = rrf_fusion(&dense, &sparse, 60);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].chunk_id, "b:0");
    }
}
