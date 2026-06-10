use crate::api::{AppError, AppState, AuthHeaders};
use axum::extract::State;
use axum::Json;
use ragfs_core::{Embedder, SearchFilter};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct RetrieveRequest {
    pub query: String,
    pub session_id: Option<String>,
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
}

pub async fn retrieve_handler(
    headers: AuthHeaders,
    State(state): State<AppState>,
    Json(body): Json<RetrieveRequest>,
) -> Result<Json<RetrieveResponse>, AppError> {
    let embedder = &state.embedder;
    let retrieval = &state.retrieval;

    let query_vector: Vec<f32> = embedder
        .embed(&body.query)
        .await
        .map_err(|e| AppError::Embed(e.to_string()))?;

    let filter = SearchFilter {
        tenant_id: headers.tenant_id,
        user_id: headers.user_id,
        session_id: None,
        expired: false,
    };

    let limit = 20;
    let fused = retrieval
        .retrieve(&query_vector, &body.query, &filter, body.session_id.as_deref(), limit)
        .await?;

    Ok(Json(RetrieveResponse {
        results: fused
            .into_iter()
            .map(|r| RetrieveResult {
                chunk_id: r.chunk_id,
                content: r.content,
                file_path: r.file_path,
                score: r.score,
                session_id: r.session_id,
            })
            .collect(),
    }))
}
