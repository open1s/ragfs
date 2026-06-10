//! ragfs-core — shared domain types and interfaces
//!
//! No storage dependencies. Pure domain model.

pub mod chunk;
pub mod error;
pub mod traits;

pub use chunk::{serialize_chunk, deserialize_chunk, Chunk, ChunkId, ChunkMetadata, MemoryType};
pub use error::{Result, RagfsError};
pub use traits::{Bm25Result, SearchFilter, SearchResult, Storage, Embedder};