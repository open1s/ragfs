use crate::llm::ApiEmbedder;
use async_trait::async_trait;
use ragfs_core::{Embedder, RagfsError, Result};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

struct BatchJob {
    text: String,
    result_tx: oneshot::Sender<Result<Vec<f32>>>,
}

/// Wraps an `ApiEmbedder` with a background batch queue.
///
/// Single `embed(text)` calls are sent to an internal queue and accumulated.
/// When `batch_size` items are queued, or `batch_timeout` elapses since the
/// first item in the current batch was received, the batch is flushed through
/// the inner embedder's `embed_batch`.
///
/// `embed_batch(texts)` bypasses the queue and calls the inner embedder
/// directly — use this when you already have a batch (e.g. file ingestion).
pub struct BatchEmbedder {
    inner: ApiEmbedder,
    sender: mpsc::UnboundedSender<BatchJob>,
}

impl BatchEmbedder {
    pub fn new(inner: ApiEmbedder, batch_size: usize, batch_timeout: Duration) -> Self {
        let (sender, rx) = mpsc::unbounded_channel();
        tokio::spawn(batch_loop(inner.clone(), rx, batch_size, batch_timeout));
        Self { inner, sender }
    }
}

async fn batch_loop(
    inner: ApiEmbedder,
    mut rx: mpsc::UnboundedReceiver<BatchJob>,
    batch_size: usize,
    batch_timeout: Duration,
) {
    loop {
        let mut batch = Vec::with_capacity(batch_size);

        // Wait for the first job in this batch
        let first = match rx.recv().await {
            Some(job) => job,
            None => return,
        };
        batch.push(first);

        // Accumulate until batch_size or timeout
        let deadline = tokio::time::Instant::now() + batch_timeout;
        loop {
            let remaining = batch_size.saturating_sub(batch.len());
            if remaining == 0 {
                break;
            }

            let Ok(Some(job)) = tokio::time::timeout_at(deadline, rx.recv()).await else {
                break;
            };
            batch.push(job);
        }

        // Extract texts and senders
        let texts: Vec<String> = batch.iter().map(|j| j.text.clone()).collect();
        let senders: Vec<oneshot::Sender<Result<Vec<f32>>>> =
            batch.into_iter().map(|j| j.result_tx).collect();

        match inner.embed_batch(texts).await {
            Ok(vecs) => {
                for (sender, vec) in senders.into_iter().zip(vecs) {
                    let _ = sender.send(Ok(vec));
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for sender in senders {
                    let _ = sender.send(Err(RagfsError::Embedding(msg.clone())));
                }
            }
        }
    }
}

#[async_trait]
impl Embedder for BatchEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let (tx, rx) = oneshot::channel();
        self.sender
            .send(BatchJob {
                text: text.to_string(),
                result_tx: tx,
            })
            .map_err(|_| RagfsError::Embedding("batch queue closed".into()))?;
        rx.await
            .map_err(|_| RagfsError::Embedding("batch task dropped".into()))?
    }

    async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_batch(texts).await
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
}
