use async_trait::async_trait;
use ragfs_core::{Embedder, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use tokio::sync::Mutex;

struct CacheInner {
    map: HashMap<String, Vec<f32>>,
    order: VecDeque<String>,
}

pub struct EmbeddingCache {
    inner: Arc<dyn Embedder>,
    cache: Mutex<CacheInner>,
    max_size: usize,
}

impl EmbeddingCache {
    pub fn new(inner: Arc<dyn Embedder>, max_size: usize) -> Self {
        Self {
            inner,
            cache: Mutex::new(CacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
            max_size: max_size.max(1),
        }
    }

    pub fn inner(&self) -> &Arc<dyn Embedder> {
        &self.inner
    }
}

#[async_trait]
impl Embedder for EmbeddingCache {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let cache = self.cache.lock().await;

        if let Some(embedding) = cache.map.get(text) {
            return Ok(embedding.clone());
        }

        // Release lock during API call
        drop(cache);
        let embedding = self.inner.embed(text).await?;
        let mut cache = self.cache.lock().await;

        // Double-check after re-acquiring (another request may have inserted)
        if !cache.map.contains_key(text) {
            if cache.map.len() >= self.max_size {
                if let Some(oldest) = cache.order.pop_front() {
                    cache.map.remove(&oldest);
                }
            }
            cache.map.insert(text.to_string(), embedding.clone());
            cache.order.push_back(text.to_string());
        }

        Ok(embedding)
    }

    async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_batch(texts).await
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::mock::MockEmbedder;

    #[tokio::test]
    async fn test_cache_hit() {
        let inner: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(4));
        let cache = EmbeddingCache::new(inner.clone(), 100);
        let dim = 4;

        // First call — miss, delegates to inner
        let v1 = cache.embed("hello").await.unwrap();
        assert_eq!(v1.len(), dim);

        // Second call — hit
        let v2 = cache.embed("hello").await.unwrap();
        assert_eq!(v1, v2);
    }

    #[tokio::test]
    async fn test_cache_eviction() {
        let inner: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(4));
        let cache = EmbeddingCache::new(inner, 3);

        cache.embed("a").await.unwrap();
        cache.embed("b").await.unwrap();
        cache.embed("c").await.unwrap();
        // "a" should be evicted now
        cache.embed("d").await.unwrap();

        let c = cache.cache.lock().await;
        assert!(!c.map.contains_key("a"), "oldest entry should be evicted");
        assert!(c.map.contains_key("d"), "newest entry should be present");
        assert!(c.map.contains_key("b"), "second entry should survive");
        assert!(c.map.contains_key("c"), "third entry should survive");
    }

    #[tokio::test]
    async fn test_cache_max_size_at_least_one() {
        let inner: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(4));
        let cache = EmbeddingCache::new(inner, 0);
        assert_eq!(cache.max_size, 1);
    }
}
