pub mod memory;
pub mod retrieve;
pub mod schema;

use crate::embedder::ApiEmbedder;
use crate::ingest::IngestPipeline;
use crate::retrieval::RetrievalEngine;
use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use std::future::Future;
use std::sync::Arc;

#[derive(Clone)]
pub struct AppState {
    pub retrieval: RetrievalEngine,
    pub embedder: Arc<ApiEmbedder>,
    pub pipeline: Arc<IngestPipeline>,
}

pub struct AuthHeaders {
    pub user_id: String,
    pub tenant_id: String,
}

#[derive(Serialize)]
pub struct ErrorBody {
    pub error: String,
}

pub enum AppError {
    MissingHeader(&'static str),
    Embed(String),
    Storage(String),
    Internal(String),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            AppError::MissingHeader(h) => (StatusCode::UNAUTHORIZED, format!("Missing {h} header")),
            AppError::Embed(e) => (StatusCode::BAD_GATEWAY, format!("embedding error: {e}")),
            AppError::Storage(e) => (StatusCode::SERVICE_UNAVAILABLE, format!("storage error: {e}")),
            AppError::Internal(e) => (StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        (status, Json(ErrorBody { error: message })).into_response()
    }
}

impl From<ragfs_core::RagfsError> for AppError {
    fn from(e: ragfs_core::RagfsError) -> Self {
        match e {
            ragfs_core::RagfsError::Embedding(s) => AppError::Embed(s),
            ragfs_core::RagfsError::Storage(s) => AppError::Storage(s),
            _ => AppError::Internal(e.to_string()),
        }
    }
}

impl<S> FromRequestParts<S> for AuthHeaders
where
    S: Send + Sync,
{
    type Rejection = AppError;

    fn from_request_parts(
        parts: &mut Parts,
        _state: &S,
    ) -> impl Future<Output = Result<Self, Self::Rejection>> + Send {
        async move {
            let user_id = parts
                .headers
                .get("x-user-id")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
                .ok_or(AppError::MissingHeader("X-User-Id"))?;

            let tenant_id = parts
                .headers
                .get("x-tenant-id")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
                .ok_or(AppError::MissingHeader("X-Tenant-Id"))?;

            Ok(Self { user_id, tenant_id })
        }
    }
}

pub fn router(state: AppState) -> axum::Router {
    use axum::routing::{delete, get, post};

    axum::Router::new()
        .route("/retrieve", post(retrieve::retrieve_handler))
        .route("/memory", post(memory::write_memory))
        .route("/memory/:chunk_id", delete(memory::delete_memory))
        .route("/schema", get(schema::schema_handler))
        .with_state(state)
}
