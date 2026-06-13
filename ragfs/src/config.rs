use directories::ProjectDirs;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub tenant_id: String,
    pub user_id: String,
    pub llm_api_key: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub turbovec_index_path: Option<PathBuf>,
    pub watched_paths: Vec<PathBuf>,
    pub embed_batch_size: usize,
    pub embed_batch_timeout_ms: u64,
    pub ttl_seconds: i64,
    pub vector_dimension: usize,
    pub reconciliation_interval_secs: u64,
    pub api_listen_addr: String,
    pub mcp_listen_addr: String,
    pub rate_limit_max_requests: usize,
    pub rate_limit_window_secs: u64,
    pub api_key: Option<String>,
    pub embedding_cache_size: usize,
}

/// Subset of Config fields for parsing ~/.config/ragfs/config.toml.
/// All fields are `Option` so serde won't error on missing values.
#[derive(Debug, Clone, Deserialize, Default)]
struct ProjectOnly {
    pub watched_paths: Option<Vec<PathBuf>>,
    pub user_id: Option<String>,
    pub tenant_id: Option<String>,
    pub llm_api_key: Option<String>,
    pub llm_base_url: Option<String>,
    pub llm_model: Option<String>,
    pub embed_batch_size: Option<usize>,
    pub embed_batch_timeout_ms: Option<u64>,
    pub ttl_seconds: Option<i64>,
    pub vector_dimension: Option<usize>,
    pub api_listen_addr: Option<String>,
    pub mcp_listen_addr: Option<String>,
    pub rate_limit_max_requests: Option<usize>,
    pub rate_limit_window_secs: Option<u64>,
    pub api_key: Option<String>,
    pub embedding_cache_size: Option<usize>,
    pub turbovec_index_path: Option<PathBuf>,
    pub reconciliation_interval_secs: Option<u64>,
}

/// Fields that can be overridden per project via `.ragfs.toml`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ProjectConfig {
    pub watched_paths: Option<Vec<PathBuf>>,
    pub user_id: Option<String>,
    pub llm_api_key: Option<String>,
    pub llm_base_url: Option<String>,
    pub llm_model: Option<String>,
    pub embed_batch_size: Option<usize>,
    pub embed_batch_timeout_ms: Option<u64>,
    pub ttl_seconds: Option<i64>,
    pub vector_dimension: Option<usize>,
    pub api_listen_addr: Option<String>,
    pub mcp_listen_addr: Option<String>,
    pub rate_limit_max_requests: Option<usize>,
    pub rate_limit_window_secs: Option<u64>,
    pub api_key: Option<String>,
    pub embedding_cache_size: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            tenant_id: "default".into(),
            user_id: "default".into(),
            llm_api_key: String::new(),
            llm_base_url: "https://api.openai.com/v1".into(),
            llm_model: "text-embedding-3-small".into(),
            turbovec_index_path: None,
            watched_paths: vec![],
            embed_batch_size: 32,
            embed_batch_timeout_ms: 500,
            ttl_seconds: 86400 * 30,
            vector_dimension: 1536,
            reconciliation_interval_secs: 300,
            api_listen_addr: "127.0.0.1:9876".into(),
            mcp_listen_addr: "127.0.0.1:9877".into(),
            rate_limit_max_requests: 100,
            rate_limit_window_secs: 60,
            api_key: None,
            embedding_cache_size: 1000,
        }
    }
}

fn project_dir() -> Option<ProjectDirs> {
    ProjectDirs::from("ai", "ragfs", "ragfs")
}

/// Walk up from `start` looking for `.ragfs.toml`. Returns the path to the
/// config file if found, or `None` if none of the ancestor directories contain one.
fn find_project_config(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start.to_path_buf());
    while let Some(dir) = current {
        let candidate = dir.join(".ragfs.toml");
        if candidate.exists() {
            return Some(candidate);
        }
        current = dir.parent().map(|p| p.to_path_buf());
    }
    None
}

/// Walk up from `start` looking for `.indexing/config.toml`. Returns the path if found.
fn find_indexing_config(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start.to_path_buf());
    while let Some(dir) = current {
        let candidate = dir.join(".indexing").join("config.toml");
        if candidate.exists() {
            return Some(candidate);
        }
        current = dir.parent().map(|p| p.to_path_buf());
    }
    None
}

/// Walk up from `start` looking for `.ragfs/config.toml`. Returns the path if found.
fn find_ragfs_config(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start.to_path_buf());
    while let Some(dir) = current {
        let candidate = dir.join(".ragfs").join("config.toml");
        if candidate.exists() {
            return Some(candidate);
        }
        current = dir.parent().map(|p| p.to_path_buf());
    }
    None
}

impl Config {
    /// Load global config, then merge project-local config files.
    ///
    /// Resolution order (later wins):
    /// 1. Built-in defaults
    /// 2. `~/.config/ragfs/config.toml` (or platform equivalent)
    /// 3. `.indexing/config.toml` found by walking up from cwd (legacy, field-level)
    /// 4. `.ragfs/config.toml` found by walking up from cwd (standard, field-level)
    /// 5. `RAGFS_CONFIG` env var (full override)
    /// 6. `.ragfs.toml` found by walking up from cwd (field-level override)
    pub fn load() -> crate::Result<Self> {
        let mut config = Self::default();

        // Try platform-specific config dir first (e.g. ~/.config/ragfs/)
        if let Some(proj_dirs) = project_dir() {
            let config_path = proj_dirs.config_dir().join("config.toml");
            if config_path.exists() {
                let content = std::fs::read_to_string(&config_path)?;
                config = toml::from_str(&content)?;
            }
        }

        // Fallback: check XDG ~/.config/ragfs/config.toml (common on macOS too)
        let xdg_config_path =
            std::path::PathBuf::from(std::env::var("XDG_CONFIG_HOME").unwrap_or_else(|_| {
                format!(
                    "{}/.config",
                    std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())
                )
            }))
            .join("ragfs")
            .join("config.toml");
        if xdg_config_path.exists() {
            let content = std::fs::read_to_string(&xdg_config_path)?;
            if let Ok(xdg_proj) = toml::from_str::<ProjectOnly>(&content) {
                config.merge_project_only(xdg_proj);
            }
        }

        // Project .indexing/config.toml (legacy, field-level override)
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(indexing_path) = find_indexing_config(&cwd) {
                if let Ok(content) = std::fs::read_to_string(&indexing_path) {
                    if let Ok(indexing_proj) = toml::from_str::<ProjectOnly>(&content) {
                        config.merge_project_only(indexing_proj);
                    }
                }
            }
        }

        // Project .ragfs/config.toml (new standard location, field-level override)
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(ragfs_path) = find_ragfs_config(&cwd) {
                if let Ok(content) = std::fs::read_to_string(&ragfs_path) {
                    if let Ok(ragfs_proj) = toml::from_str::<ProjectOnly>(&content) {
                        config.merge_project_only(ragfs_proj);
                    }
                }
            }
        }

        if let Ok(overrides) = std::env::var("RAGFS_CONFIG") {
            if !overrides.is_empty() {
                config = toml::from_str(&overrides)?;
            }
        }

        // Project-level override (.ragfs.toml) — field-level merge
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(project_path) = find_project_config(&cwd) {
                if let Ok(content) = std::fs::read_to_string(&project_path) {
                    if let Ok(project) = toml::from_str::<ProjectConfig>(&content) {
                        config.merge(project);
                    }
                }
            }
        }

        Ok(config)
    }

    /// Merge from ProjectOnly (XDG config file entries, all optional).
    fn merge_project_only(&mut self, p: ProjectOnly) {
        if let Some(v) = p.watched_paths {
            self.watched_paths = v;
        }
        if let Some(v) = p.user_id {
            self.user_id = v;
        }
        if let Some(v) = p.tenant_id {
            self.tenant_id = v;
        }
        if let Some(v) = p.llm_api_key {
            self.llm_api_key = v;
        }
        if let Some(v) = p.llm_base_url {
            self.llm_base_url = v;
        }
        if let Some(v) = p.llm_model {
            self.llm_model = v;
        }
        if let Some(v) = p.embed_batch_size {
            self.embed_batch_size = v;
        }
        if let Some(v) = p.embed_batch_timeout_ms {
            self.embed_batch_timeout_ms = v;
        }
        if let Some(v) = p.ttl_seconds {
            self.ttl_seconds = v;
        }
        if let Some(v) = p.vector_dimension {
            self.vector_dimension = v;
        }
        if let Some(v) = p.api_listen_addr {
            self.api_listen_addr = v;
        }
        if let Some(v) = p.mcp_listen_addr {
            self.mcp_listen_addr = v;
        }
        if let Some(v) = p.rate_limit_max_requests {
            self.rate_limit_max_requests = v;
        }
        if let Some(v) = p.rate_limit_window_secs {
            self.rate_limit_window_secs = v;
        }
        if let Some(v) = p.api_key {
            self.api_key = Some(v);
        }
        if let Some(v) = p.embedding_cache_size {
            self.embedding_cache_size = v;
        }
        if let Some(v) = p.turbovec_index_path {
            self.turbovec_index_path = Some(v);
        }
        if let Some(v) = p.reconciliation_interval_secs {
            self.reconciliation_interval_secs = v;
        }
    }

    fn merge(&mut self, p: ProjectConfig) {
        if let Some(v) = p.watched_paths {
            self.watched_paths = v;
        }
        if let Some(v) = p.user_id {
            self.user_id = v;
        }
        if let Some(v) = p.llm_api_key {
            self.llm_api_key = v;
        }
        if let Some(v) = p.llm_base_url {
            self.llm_base_url = v;
        }
        if let Some(v) = p.llm_model {
            self.llm_model = v;
        }
        if let Some(v) = p.embed_batch_size {
            self.embed_batch_size = v;
        }
        if let Some(v) = p.embed_batch_timeout_ms {
            self.embed_batch_timeout_ms = v;
        }
        if let Some(v) = p.ttl_seconds {
            self.ttl_seconds = v;
        }
        if let Some(v) = p.vector_dimension {
            self.vector_dimension = v;
        }
        if let Some(v) = p.api_listen_addr {
            self.api_listen_addr = v;
        }
        if let Some(v) = p.mcp_listen_addr {
            self.mcp_listen_addr = v;
        }
        if let Some(v) = p.rate_limit_max_requests {
            self.rate_limit_max_requests = v;
        }
        if let Some(v) = p.rate_limit_window_secs {
            self.rate_limit_window_secs = v;
        }
        if let Some(v) = p.api_key {
            self.api_key = Some(v);
        }
        if let Some(v) = p.embedding_cache_size {
            self.embedding_cache_size = v;
        }
    }

    pub fn collection_name(&self) -> String {
        format!("ragfs-{}", self.tenant_id)
    }

    pub fn data_dir(&self) -> PathBuf {
        PathBuf::from(".ragfs")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collection_name() {
        let mut cfg = Config::default();
        cfg.tenant_id = "acme".into();
        assert_eq!(cfg.collection_name(), "ragfs-acme");
    }

    #[test]
    fn test_merge_project_overrides() {
        let mut cfg = Config::default();
        cfg.tenant_id = "global".into();

        let project = ProjectConfig {
            llm_api_key: Some("pk-xyz".into()),
            watched_paths: Some(vec![PathBuf::from("/project")]),
            ..Default::default()
        };

        cfg.merge(project);
        assert_eq!(cfg.llm_api_key, "pk-xyz");
        assert_eq!(cfg.watched_paths, vec![PathBuf::from("/project")]);
        // unset fields keep defaults
        assert_eq!(cfg.llm_base_url, "https://api.openai.com/v1");
    }

    #[test]
    fn test_find_project_config_no_file() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(find_project_config(tmp.path()).is_none());
    }

    #[test]
    fn test_find_project_config_found() {
        let tmp = tempfile::tempdir().unwrap();
        let config_path = tmp.path().join(".ragfs.toml");
        std::fs::write(&config_path, "").unwrap();
        let found = find_project_config(tmp.path());
        assert!(found.is_some());
        assert_eq!(found.unwrap(), config_path);
    }
}
