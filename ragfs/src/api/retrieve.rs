use crate::api::{AppError, AppState, AuthHeaders};
use axum::extract::State;
use axum::Json;
use ragfs_core::SearchFilter;
use serde::{Deserialize, Serialize};
use tracing::info;

#[derive(Deserialize)]
pub struct RetrieveRequest {
    pub query: String,
    pub session_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Serialize)]
pub struct RetrieveResponse {
    pub results: Vec<RetrieveResult>,
}

#[derive(Serialize)]
pub struct RetrieveResult {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub score: f32,
    pub session_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

pub async fn retrieve_handler(
    headers: AuthHeaders,
    State(state): State<AppState>,
    Json(body): Json<RetrieveRequest>,
) -> Result<Json<RetrieveResponse>, AppError> {
    info!(
        "retrieve: query={:?} tenant={} user={}",
        body.query, headers.tenant_id, headers.user_id
    );
    let retrieval = &state.retrieval;

    let filter = SearchFilter {
        tenant_id: headers.tenant_id,
        user_id: headers.user_id,
        session_id: None,
        expired: false,
    };

    let limit = 20;

    // Try to embed; if it fails, use zero vector which will trigger content search fallback
    let query_vector = match state.embedder.embed(&body.query).await {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("embedding failed, falling back to content search: {e}");
            vec![0.0; state.embedder.dimension()]
        }
    };

    let mut fused = retrieval
        .retrieve(
            &query_vector,
            &body.query,
            &filter,
            body.session_id.as_deref(),
            limit * 3,
        )
        .await?;

    // Post-filter by tags: only keep results that match ALL requested tags
    if !body.tags.is_empty() {
        fused.retain(|r| body.tags.iter().all(|t| r.tags.contains(t)));
    }

    fused.truncate(limit);

    Ok(Json(RetrieveResponse {
        results: fused
            .into_iter()
            .map(|r| RetrieveResult {
                chunk_id: r.chunk_id,
                content: r.content,
                file_path: r.file_path,
                score: r.score,
                session_id: r.session_id,
                tags: r.tags,
            })
            .collect(),
    }))
}
