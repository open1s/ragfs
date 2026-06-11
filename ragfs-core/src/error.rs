use thiserror::Error;

pub type Result<T> = std::result::Result<T, RagfsError>;

#[derive(Debug, Clone, Error)]
pub enum RagfsError {
    #[error("chunk not found: {0}")]
    ChunkNotFound(String),

    #[error("storage error: {0}")]
    Storage(String),

    #[error("embedding error: {0}")]
    Embedding(String),

    #[error("ingest error: {0}")]
    Ingest(String),

    #[error("retrieval error: {0}")]
    Retrieval(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("IO error: {0}")]
    Io(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl From<std::io::Error> for RagfsError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

impl From<std::str::ParseBoolError> for RagfsError {
    fn from(e: std::str::ParseBoolError) -> Self {
        Self::Config(e.to_string())
    }
}

impl From<std::num::ParseIntError> for RagfsError {
    fn from(e: std::num::ParseIntError) -> Self {
        Self::Config(e.to_string())
    }
}

impl From<toml::de::Error> for RagfsError {
    fn from(e: toml::de::Error) -> Self {
        Self::Config(e.to_string())
    }
}
