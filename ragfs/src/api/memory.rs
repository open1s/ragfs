use crate::api::{AppError, AppState, AuthHeaders};
use axum::extract::{Path, Query, State};
use axum::Json;
use ragfs_core::chunk::{Chunk, ChunkId, ChunkMetadata, MemoryType};
use ragfs_core::{SearchFilter, Storage as _};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Deserialize)]
pub struct MemoryWriteRequest {
    pub content: String,
    pub memory_type: Option<String>,
    pub session_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Serialize)]
pub struct MemoryWriteResponse {
    pub chunk_id: String,
}

#[derive(Serialize)]
pub struct MemoryReadResponse {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub memory_type: Option<String>,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
    pub timestamp: i64,
    pub expires_at: i64,
}

#[derive(Deserialize)]
pub struct ListMemoryParams {
    pub tags: Option<String>,
    pub session_id: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

#[derive(Serialize)]
pub struct MemoryListResponse {
    pub results: Vec<MemoryListEntry>,
}

#[derive(Serialize)]
pub struct MemoryListEntry {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub memory_type: Option<String>,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
    pub timestamp: i64,
}

pub async fn read_memory(
    headers: AuthHeaders,
    State(state): State<AppState>,
    Path(chunk_id_str): Path<String>,
) -> Result<Json<MemoryReadResponse>, AppError> {
    let chunk_id = ChunkId::from_str_opt(&chunk_id_str)
        .ok_or_else(|| AppError::Internal(format!("invalid chunk_id: {chunk_id_str}")))?;

    let chunk = state
        .pipeline
        .sparse
        .get_chunk(&chunk_id)
        .await
        .map_err(AppError::from)?
        .ok_or_else(|| AppError::Internal("chunk not found".into()))?;

    if chunk.metadata.tenant_id != headers.tenant_id || chunk.metadata.user_id != headers.user_id {
        return Err(AppError::Internal("not found".into()));
    }

    Ok(Json(MemoryReadResponse {
        chunk_id: chunk.id.to_string(),
        content: chunk.content,
        file_path: chunk.metadata.file_path,
        memory_type: chunk.metadata.memory_type.map(|m| m.as_str().to_string()),
        session_id: chunk.metadata.session_id,
        tags: chunk.metadata.tags,
        timestamp: chunk.metadata.timestamp,
        expires_at: chunk.metadata.expires_at,
    }))
}

pub async fn list_memories(
    headers: AuthHeaders,
    State(state): State<AppState>,
    Query(params): Query<ListMemoryParams>,
) -> Result<Json<MemoryListResponse>, AppError> {
    let filter = SearchFilter {
        tenant_id: headers.tenant_id,
        user_id: headers.user_id,
        session_id: params.session_id.clone(),
        expired: false,
    };

    let tags: Vec<String> = params
        .tags
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let limit = params.limit.unwrap_or(20).min(100);
    let offset = params.offset.unwrap_or(0);

    let chunks = state
        .pipeline
        .sparse
        .list_chunks(&filter, &tags, limit, offset)
        .await
        .map_err(AppError::from)?;

    Ok(Json(MemoryListResponse {
        results: chunks
            .into_iter()
            .map(|c| MemoryListEntry {
                chunk_id: c.id.to_string(),
                content: c.content,
                file_path: c.metadata.file_path,
                memory_type: c.metadata.memory_type.map(|m| m.as_str().to_string()),
                session_id: c.metadata.session_id,
                tags: c.metadata.tags,
                timestamp: c.metadata.timestamp,
            })
            .collect(),
    }))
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
        session_id: body.session_id,
        memory_type,
        tags: body.tags,
        file_mtime: None,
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
    headers: AuthHeaders,
    State(state): State<AppState>,
    Path(chunk_id_str): Path<String>,
) -> Result<Json<serde_json::Value>, AppError> {
    let chunk_id = ChunkId::from_str_opt(&chunk_id_str)
        .ok_or_else(|| AppError::Internal(format!("invalid chunk_id: {chunk_id_str}")))?;

    // TTL-based expiry: set expires_at to now and re-upsert.
    // The chunk becomes invisible to queries and is cleaned up by compaction.
    let mut chunk = match state.pipeline.sparse.get_chunk(&chunk_id).await {
        Ok(Some(c)) => c,
        Ok(None) => return Ok(Json(serde_json::json!({"status": "deleted"}))),
        Err(e) => return Err(AppError::from(e)),
    };

    if chunk.metadata.tenant_id != headers.tenant_id || chunk.metadata.user_id != headers.user_id {
        return Err(AppError::Internal("not found".into()));
    }

    chunk.metadata.expires_at = chrono::Utc::now().timestamp();

    let vector: Vec<f32> = state
        .embedder
        .embed(&chunk.content)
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

    Ok(Json(serde_json::json!({"status": "deleted"})))
}
