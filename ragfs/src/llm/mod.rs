pub mod cache;

use async_trait::async_trait;
use ragfs_core::{Embedder, RagfsError, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone)]
pub struct LlmConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub vector_dimension: usize,
}

impl From<crate::config::Config> for LlmConfig {
    fn from(c: crate::config::Config) -> Self {
        Self {
            api_key: c.llm_api_key,
            base_url: c.llm_base_url,
            model: c.llm_model,
            vector_dimension: c.vector_dimension,
        }
    }
}

#[derive(Serialize)]
struct EmbeddingRequest {
    input: Vec<String>,
    model: String,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingDatum>,
}

#[derive(Deserialize)]
struct EmbeddingDatum {
    embedding: Vec<f32>,
    #[allow(dead_code)]
    index: usize,
}

#[derive(Clone)]
pub struct ApiEmbedder {
    client: reqwest::Client,
    config: LlmConfig,
}

impl ApiEmbedder {
    pub fn new(config: LlmConfig) -> Self {
        let client = reqwest::Client::new();
        Self { client, config }
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.config.api_key)
    }
}

#[async_trait]
impl Embedder for ApiEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch(vec![text.to_string()]).await?;
        batch
            .pop()
            .ok_or_else(|| RagfsError::Embedding("empty embedding response".into()))
    }

    async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let response = self
            .client
            .post(format!(
                "{}/embeddings",
                self.config.base_url.trim_end_matches('/')
            ))
            .header("Authorization", self.auth_header())
            .json(&EmbeddingRequest {
                input: texts,
                model: self.config.model.clone(),
            })
            .send()
            .await
            .map_err(|e| RagfsError::Embedding(format!("API request failed: {e}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(RagfsError::Embedding(format!("API error {status}: {body}")));
        }

        let body: EmbeddingResponse = response
            .json()
            .await
            .map_err(|e| RagfsError::Embedding(format!("API parse failed: {e}")))?;

        if body.data.is_empty() {
            return Err(RagfsError::Embedding("empty embedding data".into()));
        }

        Ok(body.data.into_iter().map(|d| d.embedding).collect())
    }

    fn dimension(&self) -> usize {
        self.config.vector_dimension
    }
}

/// Embedder that always returns errors. Used when no API key is configured.
/// The system degrades gracefully: ingest skips dense indexing, retrieval falls back to BM25-only.
pub struct NoopEmbedder;

#[async_trait]
impl Embedder for NoopEmbedder {
    async fn embed(&self, _text: &str) -> Result<Vec<f32>> {
        Err(RagfsError::Embedding(
            "no LLM API key configured — run BM25-only mode".into(),
        ))
    }

    async fn embed_batch(&self, _texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        Err(RagfsError::Embedding(
            "no LLM API key configured — run BM25-only mode".into(),
        ))
    }

    fn dimension(&self) -> usize {
        1536
    }
}

/// Deterministic fake embedder for testing.
/// Public so integration tests in `tests/` can use it.
pub mod mock {
    use async_trait::async_trait;
    use ragfs_core::{Embedder, Result};
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub struct MockEmbedder {
        dim: usize,
        call_count: AtomicUsize,
    }

    impl MockEmbedder {
        pub fn new(dim: usize) -> Self {
            Self {
                dim,
                call_count: AtomicUsize::new(0),
            }
        }

        #[allow(dead_code)]
        pub fn call_count(&self) -> usize {
            self.call_count.load(Ordering::Relaxed)
        }

        fn make_vector(&self, seed: usize) -> Vec<f32> {
            (0..self.dim)
                .map(|i| ((i + seed * 7) % 1000) as f32 / 1000.0)
                .collect()
        }
    }

    #[async_trait]
    impl Embedder for MockEmbedder {
        async fn embed(&self, text: &str) -> Result<Vec<f32>> {
            self.call_count.fetch_add(1, Ordering::Relaxed);
            Ok(self.make_vector(text.len()))
        }

        async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
            self.call_count.fetch_add(texts.len(), Ordering::Relaxed);
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, t)| self.make_vector(t.len() + i))
                .collect())
        }

        fn dimension(&self) -> usize {
            self.dim
        }
    }
}
