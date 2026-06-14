use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::{error, info};

#[derive(Debug, Clone)]
pub enum FsEvent {
    Created(PathBuf),
    Modified(PathBuf),
    Deleted(PathBuf),
}

pub struct FileWatcher {
    watcher: RecommendedWatcher,
    paths: Vec<PathBuf>,
}

impl FileWatcher {
    pub fn new(
        paths: Vec<PathBuf>,
        event_tx: mpsc::Sender<FsEvent>,
    ) -> Result<Self, notify::Error> {
        let paths_clone = paths.clone();
        let event_tx_clone = event_tx.clone();

        let watcher = notify::recommended_watcher(
            move |res: std::result::Result<notify::Event, notify::Error>| match res {
                Ok(event) => {
                    for path in event.paths {
                        if !is_indexable_file(&path) {
                            continue;
                        }
                        let fs_event = match event.kind {
                            notify::EventKind::Create(_) => Some(FsEvent::Created(path.clone())),
                            notify::EventKind::Modify(_) => Some(FsEvent::Modified(path.clone())),
                            notify::EventKind::Remove(_) => Some(FsEvent::Deleted(path.clone())),
                            _ => None,
                        };
                        if let Some(evt) = fs_event {
                            if let Err(e) = event_tx_clone.blocking_send(evt) {
                                error!("failed to send fs event: {}", e);
                            }
                        }
                    }
                }
                Err(e) => {
                    error!("watch error: {}", e);
                }
            },
        )?;

        let mut watcher = watcher;
        for path in &paths_clone {
            if path.exists() {
                if let Err(e) = watcher.watch(path, RecursiveMode::Recursive) {
                    error!("failed to watch path {:?}: {}", path, e);
                }
            }
        }

        Ok(Self {
            watcher,
            paths: paths_clone,
        })
    }

    pub fn watch(&mut self, path: &Path) -> Result<(), notify::Error> {
        self.watcher.watch(path, RecursiveMode::Recursive)?;
        if !self.paths.contains(&path.to_path_buf()) {
            self.paths.push(path.to_path_buf());
        }
        info!("now watching {:?}", path);
        Ok(())
    }

    pub fn unwatch(&mut self, path: &Path) -> Result<(), notify::Error> {
        self.watcher.unwatch(path)?;
        self.paths.retain(|p| p != path);
        info!("stopped watching {:?}", path);
        Ok(())
    }
}

/// Creates a debounced watcher that coalesces same-file events within the given window.
/// Returns a `FileWatcher` and a debounced event receiver.
pub fn debounced_watcher(
    paths: Vec<PathBuf>,
    debounce_ms: u64,
) -> Result<(FileWatcher, mpsc::Receiver<FsEvent>), notify::Error> {
    let (raw_tx, mut raw_rx) = mpsc::channel(256);
    let (debounced_tx, debounced_rx) = mpsc::channel(256);

    let watcher = FileWatcher::new(paths, raw_tx)?;

    tokio::spawn(async move {
        let debouncer = Debouncer::new(Duration::from_millis(debounce_ms));
        while let Some(event) = raw_rx.recv().await {
            let path = match &event {
                FsEvent::Created(p) | FsEvent::Modified(p) | FsEvent::Deleted(p) => p,
            };
            if debouncer.should_forward(path) {
                let _ = debounced_tx.send(event).await;
            }
        }
    });

    Ok((watcher, debounced_rx))
}

struct Debouncer {
    last_forwarded: Mutex<HashMap<PathBuf, Instant>>,
    duration: Duration,
}

impl Debouncer {
    fn new(duration: Duration) -> Self {
        Self {
            last_forwarded: Mutex::new(HashMap::new()),
            duration,
        }
    }

    fn should_forward(&self, path: &Path) -> bool {
        let mut last = self.last_forwarded.lock().unwrap();
        let now = Instant::now();
        if let Some(t) = last.get(path) {
            if now.duration_since(*t) < self.duration {
                return false;
            }
        }
        last.insert(path.to_path_buf(), now);
        true
    }
}

pub fn is_indexable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }

    let extensions = [
        "rs", "py", "ts", "tsx", "js", "jsx", "go", "java", "c", "cpp", "h", "hpp", "md", "txt",
        "json", "toml", "yaml", "yml", "xml", "html", "css", "scss", "sh", "bash", "zsh", "ps1",
        "sql", "graphql", "vue", "svelte", "pdf", "docx", "pptx",
    ];

    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| extensions.contains(&ext.to_lowercase().as_str()))
        .unwrap_or(false)
}

pub async fn scan_existing_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for path in paths {
        if !path.exists() {
            continue;
        }
        collect_files_recursive(path, &mut files).await;
    }
    files
}

async fn collect_files_recursive(dir: &Path, files: &mut Vec<PathBuf>) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let mut entries = match tokio::fs::read_dir(&current).await {
            Ok(v) => v,
            Err(_) => continue,
        };
        while let Some(entry) = entries.next_entry().await.transpose() {
            if let Ok(entry) = entry {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if is_indexable_file(&path) {
                    files.push(path);
                }
            }
        }
    }
}
