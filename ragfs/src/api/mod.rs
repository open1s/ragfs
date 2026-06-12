pub mod health;
pub mod memory;
pub mod retrieve;
pub mod schema;

use crate::config::Config;
use crate::ingest::IngestPipeline;
use crate::retrieval::RetrievalEngine;
use axum::extract::{FromRequestParts, Request, State};
use axum::http::request::Parts;
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ragfs_core::Embedder;
use serde::Serialize;
use serde_json::json;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub retrieval: RetrievalEngine,
    pub embedder: Arc<dyn Embedder>,
    pub pipeline: Arc<IngestPipeline>,
    pub rate_limiter: Arc<RateLimiter>,
    pub metrics: Arc<Metrics>,
    pub api_key: Option<String>,
}

// ---- Rate Limiter ----

pub struct RateLimiter {
    max_requests: usize,
    window_duration: Duration,
    buckets: RwLock<HashMap<String, Bucket>>,
}

struct Bucket {
    count: usize,
    window_start: Instant,
}

impl RateLimiter {
    pub fn new(max_requests: usize, window_secs: u64) -> Self {
        Self {
            max_requests,
            window_duration: Duration::from_secs(window_secs),
            buckets: RwLock::new(HashMap::new()),
        }
    }

    pub async fn check(&self, key: &str) -> Result<(), StatusCode> {
        let mut buckets = self.buckets.write().await;
        let now = Instant::now();
        let bucket = buckets.entry(key.to_string()).or_insert(Bucket {
            count: 0,
            window_start: now,
        });

        if now.duration_since(bucket.window_start) > self.window_duration {
            bucket.count = 0;
            bucket.window_start = now;
        }

        if bucket.count >= self.max_requests {
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }

        bucket.count += 1;
        Ok(())
    }
}

// ---- Metrics ----

pub struct Metrics {
    pub requests_total: AtomicU64,
    pub errors_total: AtomicU64,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
        }
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Auth Headers (hardened) ----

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
            AppError::Storage(e) => (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("storage error: {e}"),
            ),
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

/// Validates X-User-Id and X-Tenant-Id are present and non-empty.
impl<S> FromRequestParts<S> for AuthHeaders
where
    S: Send + Sync,
{
    type Rejection = AppError;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let user_id = parts
            .headers
            .get("x-user-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or(AppError::MissingHeader("X-User-Id"))?;

        let tenant_id = parts
            .headers
            .get("x-tenant-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or(AppError::MissingHeader("X-Tenant-Id"))?;

        Ok(Self { user_id, tenant_id })
    }
}

// ---- Middleware ----

/// Optional API key check. Exempts health endpoint (applied only to API routes).
async fn api_key_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    if let Some(ref expected) = state.api_key {
        let provided = request
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok());
        let ok = matches!(provided, Some(key) if key == expected);
        if !ok {
            return (
                StatusCode::UNAUTHORIZED,
                Json(ErrorBody {
                    error: "invalid or missing X-Api-Key".into(),
                }),
            )
                .into_response();
        }
    }
    next.run(request).await
}

/// Counts requests + errors; enforces per-tenant rate limit.
async fn rate_limit_metrics_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let tenant = request
        .headers()
        .get("x-tenant-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown");

    if let Err(status) = state.rate_limiter.check(tenant).await {
        state.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        return (status, Json(json!({"error": "rate limit exceeded"}))).into_response();
    }

    let response = next.run(request).await;

    if !response.status().is_success() {
        state.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
    }

    response
}

// ---- Router ----

pub fn router(state: AppState) -> axum::Router {
    use axum::routing::{get, post};

    let api_routes = axum::Router::new()
        .route("/retrieve", post(retrieve::retrieve_handler))
        .route(
            "/memory",
            post(memory::write_memory).get(memory::list_memories),
        )
        .route(
            "/memory/{chunk_id}",
            get(memory::read_memory).delete(memory::delete_memory),
        )
        .route("/schema", get(schema::schema_handler))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            api_key_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            rate_limit_metrics_middleware,
        ))
        .with_state(state.clone());

    axum::Router::new()
        .route("/health", get(health::health_handler))
        .with_state(state)
        .merge(api_routes)
}

// ---- Tests ----

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_rate_limiter_accepts_within_limit() {
        let limiter = RateLimiter::new(3, 60);
        assert!(limiter.check("tenant-a").await.is_ok());
        assert!(limiter.check("tenant-a").await.is_ok());
        assert!(limiter.check("tenant-a").await.is_ok());
    }

    #[tokio::test]
    async fn test_rate_limiter_rejects_above_limit() {
        let limiter = RateLimiter::new(2, 60);
        assert!(limiter.check("tenant-a").await.is_ok());
        assert!(limiter.check("tenant-a").await.is_ok());
        assert_eq!(
            limiter.check("tenant-a").await,
            Err(StatusCode::TOO_MANY_REQUESTS)
        );
    }

    #[tokio::test]
    async fn test_rate_limiter_separate_buckets() {
        let limiter = RateLimiter::new(1, 60);
        assert!(limiter.check("tenant-a").await.is_ok());
        assert_eq!(
            limiter.check("tenant-a").await,
            Err(StatusCode::TOO_MANY_REQUESTS)
        );
        assert!(limiter.check("tenant-b").await.is_ok());
    }

    #[tokio::test]
    async fn test_metrics_increment() {
        let metrics = Metrics::new();
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 0);
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 1);
        metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        assert_eq!(metrics.errors_total.load(Ordering::Relaxed), 1);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::llm::mock::MockEmbedder;
    use crate::storage::{TantivyStorage, TurboVecStorage};
    use axum::http::StatusCode;
    use serde_json::Value;

    const DIM: usize = 16;

    struct TestApp {
        state: AppState,
        _tmp: tempfile::TempDir,
    }

    impl TestApp {
        fn with_defaults() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let data_dir = tmp.path();

            let turbovec = Arc::new(TurboVecStorage::new(DIM, 4).unwrap());
            let tantivy = Arc::new(TantivyStorage::new(&data_dir.join("tantivy")).unwrap());
            let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(DIM));
            let config = Arc::new(crate::config::Config {
                vector_dimension: DIM,
                tenant_id: "test".into(),
                ..Default::default()
            });
            let pipeline = Arc::new(IngestPipeline::new(
                turbovec.clone(),
                tantivy.clone(),
                embedder.clone(),
                config,
            ));

            let retrieval = RetrievalEngine::new(turbovec, tantivy);

            let config = Arc::new(ragfs::config::Config::default());

            Self {
                state: AppState {
                    retrieval,
                    embedder,
                    pipeline,
                    rate_limiter: Arc::new(RateLimiter::new(10000, 1)),
                    metrics: Arc::new(Metrics::new()),
                    api_key: None,
                    config,
                },
                _tmp: tmp,
            }
        }

        fn with_api_key(api_key: &str) -> Self {
            let mut app = Self::with_defaults();
            app.state.api_key = Some(api_key.to_string());
            app
        }

        fn with_strict_rate_limit(max_requests: usize) -> Self {
            let mut app = Self::with_defaults();
            app.state.rate_limiter = Arc::new(RateLimiter::new(max_requests, 60));
            app
        }
    }

    async fn spawn_test_server(state: AppState) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(state);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let resp = reqwest::get(format!("{base}/health")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["status"], "ok");
    }

    #[tokio::test]
    async fn test_health_endpoint_no_auth_required() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;
        let resp = reqwest::get(format!("{base}/health")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_schema_endpoint() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let resp = reqwest::get(format!("{base}/schema")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        let tools = body.as_array().unwrap();
        assert!(tools.len() >= 2, "expected at least 2 tools");
        assert_eq!(tools[0]["name"], "memory_retrieve");
        assert_eq!(tools[1]["name"], "memory_write");
    }

    #[tokio::test]
    async fn test_write_memory_and_retrieve() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let write_resp = reqwest::Client::new()
            .post(format!("{base}/memory"))
            .header("X-User-Id", "user1")
            .header("X-Tenant-Id", "tenant1")
            .json(&serde_json::json!({
                "content": "hello world test content",
                "memory_type": "note",
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(write_resp.status(), StatusCode::OK);
        let write_body: Value = write_resp.json().await.unwrap();
        let chunk_id = write_body["chunk_id"].as_str().unwrap().to_string();
        assert!(!chunk_id.is_empty());

        let retrieve_resp = reqwest::Client::new()
            .post(format!("{base}/retrieve"))
            .header("X-User-Id", "user1")
            .header("X-Tenant-Id", "tenant1")
            .json(&serde_json::json!({"query": "hello world"}))
            .send()
            .await
            .unwrap();
        assert_eq!(retrieve_resp.status(), StatusCode::OK);
        let retrieve_body: Value = retrieve_resp.json().await.unwrap();
        let results = retrieve_body["results"].as_array().unwrap();
        assert!(!results.is_empty(), "expected at least one result");
        assert_eq!(results[0]["chunk_id"], chunk_id);

        let delete_resp = reqwest::Client::new()
            .delete(format!("{base}/memory/{chunk_id}"))
            .header("X-User-Id", "user1")
            .header("X-Tenant-Id", "tenant1")
            .send()
            .await
            .unwrap();
        assert_eq!(delete_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_requires_auth_headers() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        // Missing X-User-Id
        let resp = reqwest::Client::new()
            .post(format!("{base}/memory"))
            .header("X-Tenant-Id", "t")
            .json(&serde_json::json!({"content": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Missing X-Tenant-Id
        let resp = reqwest::Client::new()
            .post(format!("{base}/memory"))
            .header("X-User-Id", "u")
            .json(&serde_json::json!({"content": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_retrieve_empty_db_returns_empty() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let resp = reqwest::Client::new()
            .post(format!("{base}/retrieve"))
            .header("X-User-Id", "u")
            .header("X-Tenant-Id", "t")
            .json(&serde_json::json!({"query": "nonexistent"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert!(body["results"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_api_key_required() {
        let app = TestApp::with_api_key("secret-123");
        let base = spawn_test_server(app.state).await;

        // Without API key — 401
        let resp = reqwest::Client::new()
            .get(format!("{base}/schema"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // With wrong API key — 401
        let resp = reqwest::Client::new()
            .get(format!("{base}/schema"))
            .header("X-Api-Key", "wrong-key")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // With correct API key — 200
        let resp = reqwest::Client::new()
            .get(format!("{base}/schema"))
            .header("X-Api-Key", "secret-123")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_rate_limiting_429() {
        let app = TestApp::with_strict_rate_limit(2);
        let base = spawn_test_server(app.state).await;

        let client = reqwest::Client::new();
        // First two should succeed
        let r1 = client
            .post(format!("{base}/retrieve"))
            .header("X-User-Id", "u")
            .header("X-Tenant-Id", "t")
            .json(&serde_json::json!({"query": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);

        let r2 = client
            .post(format!("{base}/retrieve"))
            .header("X-User-Id", "u")
            .header("X-Tenant-Id", "t")
            .json(&serde_json::json!({"query": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);

        // Third should be rate-limited
        let r3 = client
            .post(format!("{base}/retrieve"))
            .header("X-User-Id", "u")
            .header("X-Tenant-Id", "t")
            .json(&serde_json::json!({"query": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn test_read_memory_endpoint() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        // Write a memory
        let write_resp = reqwest::Client::new()
            .post(format!("{base}/memory"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .json(&serde_json::json!({"content": "read test content"}))
            .send()
            .await
            .unwrap();
        assert_eq!(write_resp.status(), StatusCode::OK);
        let chunk_id = write_resp.json::<Value>().await.unwrap()["chunk_id"]
            .as_str()
            .unwrap()
            .to_string();

        // Read it back
        let read_resp = reqwest::Client::new()
            .get(format!("{base}/memory/{chunk_id}"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .send()
            .await
            .unwrap();
        assert_eq!(read_resp.status(), StatusCode::OK);
        let body: Value = read_resp.json().await.unwrap();
        assert_eq!(body["chunk_id"], chunk_id);
        assert_eq!(body["content"], "read test content");
    }

    #[tokio::test]
    async fn test_read_memory_not_found() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let resp = reqwest::Client::new()
            .get(format!(
                "{base}/memory/00000000-0000-0000-0000-000000000000:0"
            ))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn test_list_memories_endpoint() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let client = reqwest::Client::new();

        // Write two memories
        for i in 0..2 {
            client
                .post(format!("{base}/memory"))
                .header("X-User-Id", "u1")
                .header("X-Tenant-Id", "t1")
                .json(&serde_json::json!({"content": format!("list test {i}")}))
                .send()
                .await
                .unwrap();
        }

        // List with same tenant/user
        let list_resp = client
            .get(format!("{base}/memory"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .send()
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let body: Value = list_resp.json().await.unwrap();
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
    }

    #[tokio::test]
    async fn test_list_memories_tag_filter() {
        let app = TestApp::with_defaults();
        let base = spawn_test_server(app.state).await;

        let client = reqwest::Client::new();

        // Write memory with tag "important"
        client
            .post(format!("{base}/memory"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .json(&serde_json::json!({
                "content": "important note",
                "tags": ["important"]
            }))
            .send()
            .await
            .unwrap();

        // Write memory without tag
        client
            .post(format!("{base}/memory"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .json(&serde_json::json!({"content": "random note"}))
            .send()
            .await
            .unwrap();

        // List filtered by tag "important"
        let list_resp = client
            .get(format!("{base}/memory?tags=important"))
            .header("X-User-Id", "u1")
            .header("X-Tenant-Id", "t1")
            .send()
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let body: Value = list_resp.json().await.unwrap();
        let results = body["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["content"], "important note");
    }
}
