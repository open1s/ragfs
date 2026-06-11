pub mod batch;

pub use crate::llm::ApiEmbedder;
pub use batch::BatchEmbedder;

#[cfg(feature = "local-embedding")]
pub mod local;
