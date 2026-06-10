pub mod watcher;
pub mod chunker;
pub mod pipeline;

pub use pipeline::IngestPipeline;
pub use watcher::{debounced_watcher, FileWatcher, FsEvent};