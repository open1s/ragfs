//! ragfs-core — shared domain types and interfaces
//!
//! No storage dependencies. Pure domain model.

pub mod chunk;
pub mod error;
pub mod traits;

pub use chunk::{deserialize_chunk, serialize_chunk, Chunk, ChunkId, ChunkMetadata, MemoryType};
pub use error::{RagfsError, Result};
pub use traits::{Bm25Result, Embedder, SearchFilter, SearchResult, Storage};
