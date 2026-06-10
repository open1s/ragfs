use crate::api::{AppError, AppState, AuthHeaders};
use axum::extract::{Path, State};
use axum::Json;
use ragfs_core::chunk::{Chunk, ChunkId, ChunkMetadata, MemoryType};
use ragfs_core::{Embedder, Storage as _};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Deserialize)]
pub struct MemoryWriteRequest {
    pub content: String,
    pub memory_type: Option<String>,
}

#[derive(Serialize)]
pub struct MemoryWriteResponse {
    pub chunk_id: String,
}

pub async fn write_memory(
    headers: AuthHeaders,
    State(state): State<AppState>,
    Json(body): Json<MemoryWriteRequest>,
) -> Result<Json<MemoryWriteResponse>, AppError> {
    let file_uuid = Uuid::new_v4();
    let chunk_id = ChunkId::initial(file_uuid);

    let memory_type = body
        .memory_type
        .as_deref()
        .and_then(MemoryType::from_str_opt);

    let metadata = ChunkMetadata {
        tenant_id: headers.tenant_id,
        user_id: headers.user_id,
        file_path: format!("memory://{}", chunk_id),
        timestamp: chrono::Utc::now().timestamp(),
        expires_at: chrono::Utc::now()
            .checked_add_signed(chrono::Duration::days(365))
            .map(|t| t.timestamp())
            .unwrap_or(i64::MAX),
        session_id: None,
        memory_type,
    };

    let chunk = Chunk {
        id: chunk_id,
        content: body.content.clone(),
        metadata,
    };

    let vector: Vec<f32> = state
        .embedder
        .embed(&body.content)
        .await
        .map_err(|e| AppError::Embed(e.to_string()))?;

    state
        .pipeline
        .dense
        .upsert_chunk(&chunk, &vector)
        .await
        .map_err(AppError::from)?;

    state
        .pipeline
        .sparse
        .upsert_chunk(&chunk, &vector)
        .await
        .map_err(AppError::from)?;

    Ok(Json(MemoryWriteResponse {
        chunk_id: chunk.id.to_string(),
    }))
}

pub async fn delete_memory(
    _headers: AuthHeaders,
    State(state): State<AppState>,
    Path(chunk_id_str): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let chunk_id = ChunkId::from_str_opt(&chunk_id_str)
        .ok_or_else(|| AppError::Internal(format!("invalid chunk_id: {chunk_id_str}")))?;

    state
        .pipeline
        .dense
        .delete_chunk(&chunk_id)
        .await
        .map_err(AppError::from)?;

    state
        .pipeline
        .sparse
        .delete_chunk(&chunk_id)
        .await
        .map_err(AppError::from)?;

    Ok(Json(serde_json::json!({"status": "deleted"})))
}
