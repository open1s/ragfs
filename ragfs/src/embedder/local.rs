use async_trait::async_trait;
use candle_core::{Device, Tensor, D};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use ragfs_core::{Embedder, RagfsError, Result};
use std::path::PathBuf;
use tokenizers::Tokenizer;

fn find_in_hf_cache(relative: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let base = PathBuf::from(home).join(".cache/huggingface/hub");
    let snapshot_dir = base.join("models--sentence-transformers--all-MiniLM-L6-v2/snapshots");
    let dir = std::fs::read_dir(&snapshot_dir).ok()?;
    let mut snapshots: Vec<PathBuf> = dir.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    snapshots.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    snapshots.last().and_then(|snap| {
        let file = snap.join(relative);
        if file.exists() {
            Some(file)
        } else {
            None
        }
    })
}

pub struct LocalEmbedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
    dim: usize,
}

impl LocalEmbedder {
    pub fn new(_cfg_dim: usize) -> Result<Self> {
        let device = Device::Cpu;

        let load_path = |name: &str| -> Result<PathBuf> {
            if let Some(cached) = find_in_hf_cache(name) {
                return Ok(cached);
            }
            Err(RagfsError::Embedding(format!(
                "model file not found in HF cache: {name}"
            )))
        };

        let config_path = load_path("config.json")?;
        let tokenizer_path = load_path("tokenizer.json")?;
        let weights_path = load_path("model.safetensors")?;

        let config_str = std::fs::read_to_string(config_path)
            .map_err(|e| RagfsError::Embedding(format!("failed to read config.json: {e}")))?;
        let config: Config = serde_json::from_str(&config_str)
            .map_err(|e| RagfsError::Embedding(format!("failed to parse config.json: {e}")))?;

        let dim = config.hidden_size;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| RagfsError::Embedding(format!("failed to load tokenizer: {e}")))?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DTYPE, &device)
                .map_err(|e| RagfsError::Embedding(format!("failed to load weights: {e}")))?
        };

        let model = BertModel::load(vb, &config)
            .map_err(|e| RagfsError::Embedding(format!("failed to build model: {e}")))?;

        Ok(Self {
            model,
            tokenizer,
            device,
            dim,
        })
    }

    fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| RagfsError::Embedding(format!("tokenization failed: {e}")))?;

        let input_ids = Tensor::from_slice(
            encoding.get_ids(),
            (1, encoding.get_ids().len()),
            &self.device,
        )
        .map_err(candle_err)?;
        let token_type_ids = Tensor::from_slice(
            encoding.get_type_ids(),
            (1, encoding.get_type_ids().len()),
            &self.device,
        )
        .map_err(candle_err)?;
        let attention_mask = Tensor::from_slice(
            encoding.get_attention_mask(),
            (1, encoding.get_attention_mask().len()),
            &self.device,
        )
        .map_err(candle_err)?;

        let output = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))
            .map_err(candle_err)?;

        pool_and_normalize(&output, &attention_mask, self.dim)
    }

    fn embed_batch_impl(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let encodings: Vec<_> = texts
            .iter()
            .map(|t| {
                self.tokenizer
                    .encode(t.as_str(), true)
                    .map_err(|e| RagfsError::Embedding(format!("tokenization failed: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;

        if encodings.is_empty() {
            return Ok(vec![]);
        }

        let batch_size = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0);

        let mut all_input_ids = Vec::with_capacity(batch_size * max_len);
        let mut all_token_type_ids = Vec::with_capacity(batch_size * max_len);
        let mut all_attention_mask = Vec::with_capacity(batch_size * max_len);

        for encoding in &encodings {
            let ids = encoding.get_ids();
            let tt = encoding.get_type_ids();
            let mask = encoding.get_attention_mask();
            let pad_len = max_len - ids.len();

            all_input_ids.extend_from_slice(ids);
            all_input_ids.extend(std::iter::repeat_n(&0u32, pad_len));

            all_token_type_ids.extend_from_slice(tt);
            all_token_type_ids.extend(std::iter::repeat_n(&0u32, pad_len));

            all_attention_mask.extend_from_slice(mask);
            all_attention_mask.extend(std::iter::repeat_n(&0u32, pad_len));
        }

        let input_ids = Tensor::from_slice(&all_input_ids, (batch_size, max_len), &self.device)
            .map_err(candle_err)?;
        let token_type_ids =
            Tensor::from_slice(&all_token_type_ids, (batch_size, max_len), &self.device)
                .map_err(candle_err)?;
        let attention_mask =
            Tensor::from_slice(&all_attention_mask, (batch_size, max_len), &self.device)
                .map_err(candle_err)?;

        let output = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))
            .map_err(candle_err)?;

        let mut results = Vec::with_capacity(batch_size);
        let output = output.to_vec3::<f32>().map_err(candle_err)?;
        let mask_vec = attention_mask.to_vec2::<u32>().map_err(candle_err)?;

        for i in 0..batch_size {
            let seq_len = encodings[i].get_ids().len();
            let out: Vec<f32> = output[i][..seq_len].iter().flatten().copied().collect();
            let mask: Vec<u32> = mask_vec[i][..seq_len].to_vec();
            let t = Tensor::from_slice(&out, (1, seq_len, self.dim), &self.device)
                .map_err(candle_err)?;
            let m = Tensor::from_slice(&mask, (1, seq_len), &self.device).map_err(candle_err)?;
            results.push(pool_and_normalize(&t, &m, self.dim)?);
        }

        Ok(results)
    }
}

fn candle_err(e: candle_core::Error) -> RagfsError {
    RagfsError::Embedding(format!("candle error: {e}"))
}

fn pool_and_normalize(output: &Tensor, attention_mask: &Tensor, dim: usize) -> Result<Vec<f32>> {
    let attention_mask = attention_mask.to_dtype(DTYPE).map_err(candle_err)?;
    let mask = attention_mask.unsqueeze(D::Minus1).map_err(candle_err)?;
    let masked = output.broadcast_mul(&mask).map_err(candle_err)?;
    let summed = masked.sum(1).map_err(candle_err)?;
    let count = mask.sum(1).map_err(candle_err)?;
    let mean_pooled = summed.broadcast_div(&count).map_err(candle_err)?;

    let norm = mean_pooled
        .sqr()
        .map_err(candle_err)?
        .sum(1)
        .map_err(candle_err)?
        .sqrt()
        .map_err(candle_err)?;
    let normalized = mean_pooled.broadcast_div(&norm).map_err(candle_err)?;

    let values = normalized.flatten_all().map_err(candle_err)?;
    let v: Vec<f32> = values.to_vec1().map_err(candle_err)?;

    if v.len() != dim {
        return Err(RagfsError::Embedding(format!(
            "expected {dim} dims, got {}",
            v.len()
        )));
    }
    Ok(v)
}

#[async_trait]
impl Embedder for LocalEmbedder {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_one(text)
    }

    async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        self.embed_batch_impl(&texts)
    }

    fn dimension(&self) -> usize {
        self.dim
    }
}

/// Build a LocalEmbedder, running model download/load on a blocking thread.
pub async fn build_local_embedder(dim: usize) -> Result<impl Embedder> {
    tokio::task::spawn_blocking(move || LocalEmbedder::new(dim))
        .await
        .map_err(|e| RagfsError::Embedding(format!("task join failed: {e}?")))?
}
