use clap::{Parser, Subcommand};
use reqwest::Client;
use serde_json::Value;
use std::path::PathBuf;

#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[derive(Parser)]
#[command(name = "ragfs", about = "Memory RAG sidecar — CLI + daemon")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[arg(short = 'C', long, default_value = ".")]
    pub project_dir: PathBuf,

    #[arg(long, default_value = "http://127.0.0.1:9876", env = "RAGFS_ADDR")]
    pub addr: String,

    #[arg(long, default_value = "default", env = "RAGFS_TENANT")]
    pub tenant: String,

    #[arg(long, default_value = "default", env = "RAGFS_USER")]
    pub user: String,

    #[arg(long, env = "RAGFS_API_KEY")]
    pub api_key: Option<String>,

    /// Internal: started as daemon child process
    #[arg(long, hide = true)]
    pub daemon: bool,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Initialize ragfs configuration in the current project
    Init {
        /// Paths to watch (defaults to current directory ".")
        paths: Option<Vec<String>>,
    },
    /// Search memory with a natural language query
    Query {
        query: String,
        #[arg(long)]
        tags: Option<String>,
        #[arg(long, default_value = "10")]
        top_n: usize,
    },
    /// Store a new memory entry
    Write {
        content: String,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        memory_type: Option<String>,
        #[arg(long)]
        tags: Option<String>,
    },
    /// Get a memory entry by ID
    Get { chunk_id: String },
    /// List memory entries
    List {
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        tags: Option<String>,
        #[arg(long, default_value = "50")]
        limit: usize,
        #[arg(long, default_value = "0")]
        offset: usize,
    },
    /// Delete a memory entry by ID
    Delete { chunk_id: String },
    /// Run as MCP server
    Mcp {
        /// Transport type: "stdio" or "http"
        #[arg(short, long, default_value = "stdio")]
        transport: String,
        /// URL for HTTP transport (e.g., http://127.0.0.1:9877)
        #[arg(long)]
        url: Option<String>,
    },
    /// Start the daemon in background
    Start,
    /// Stop the running daemon
    Stop,
    /// Restart the daemon
    Restart,
    /// Check daemon status
    Status,
}

impl Cli {
    fn headers(&self) -> reqwest::header::HeaderMap {
        use reqwest::header::HeaderName;
        let mut h = reqwest::header::HeaderMap::new();
        h.insert(
            HeaderName::from_static("x-tenant-id"),
            self.tenant.parse().unwrap(),
        );
        h.insert(
            HeaderName::from_static("x-user-id"),
            self.user.parse().unwrap(),
        );
        if let Some(ref key) = self.api_key {
            h.insert(HeaderName::from_static("x-api-key"), key.parse().unwrap());
        }
        h
    }

    fn base_url(&self) -> String {
        self.addr.trim_end_matches('/').to_string()
    }

    fn do_init(paths: Option<&[String]>) -> Result<(), String> {
        let config_dir = PathBuf::from(".ragfs");
        let config_path = config_dir.join("config.toml");

        if config_path.exists() {
            return Err(format!(
                "{} already exists, not overwriting",
                config_path.display()
            ));
        }

        let watched_paths: Vec<String> = match paths {
            Some(p) => p.to_vec(),
            None => vec![".".to_string()],
        };

        let watched_str = watched_paths
            .iter()
            .map(|p| format!(r#""{}""#, p))
            .collect::<Vec<_>>()
            .join(", ");

        let config_content = format!(
            r#"# ragfs configuration
# This file overrides ~/.config/ragfs/config.toml

# Directories to watch for file changes
watched_paths = [{watched_str}]

# Server addresses
api_listen_addr = "127.0.0.1:9876"
mcp_listen_addr = "127.0.0.1:9877"

# API key for authenticating requests (optional)
# api_key = "sk-..."

# Embedding dimensions
vector_dimension = 1536

# LLM / embedding API
# llm_api_key = "..."
# llm_base_url = "https://api.openai.com/v1"
# llm_model = "text-embedding-3-small"

# Memory TTL in seconds (30 days)
ttl_seconds = 2592000

# Rate limiting
# rate_limit_max_requests = 100
# rate_limit_window_secs = 60
"#,
            watched_str = watched_str,
        );

        std::fs::create_dir_all(&config_dir)
            .map_err(|e| format!("failed to create {}: {}", config_dir.display(), e))?;
        std::fs::write(&config_path, config_content)
            .map_err(|e| format!("failed to write {}: {}", config_path.display(), e))?;

        println!("Created {}", config_path.display());
        println!("Run 'ragfs' to start the daemon in this directory.");
        Ok(())
    }

    pub async fn run(&self, cmd: &Commands) -> Result<(), String> {
        // Change to project directory for all commands
        let project_dir = if self.project_dir.is_absolute() {
            self.project_dir.clone()
        } else {
            std::env::current_dir()
                .map_err(|e| e.to_string())?
                .join(&self.project_dir)
        };
        if !project_dir.exists() {
            return Err(format!(
                "project directory not found: {}",
                project_dir.display()
            ));
        }
        std::env::set_current_dir(&project_dir).map_err(|e| {
            format!(
                "failed to change to project dir {}: {}",
                project_dir.display(),
                e
            )
        })?;

        match cmd {
            Commands::Init { paths } => {
                return Self::do_init(paths.as_deref());
            }
            Commands::Mcp { transport, url } => {
                return Self::do_mcp(transport, url.as_deref()).await;
            }
            Commands::Query { query, tags, top_n } => {
                let client = Client::builder()
                    .default_headers(self.headers())
                    .build()
                    .map_err(|e| format!("failed to build client: {e}"))?;
                let mut body = serde_json::json!({ "query": query, "top_n": top_n });
                if let Some(t) = tags {
                    body["tags"] =
                        serde_json::json!(t.split(',').map(|s| s.trim()).collect::<Vec<_>>());
                }
                let resp = client
                    .post(format!("{}/retrieve", self.base_url()))
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| format!("request failed: {e}"))?;
                let status = resp.status();
                let v: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("parse failed: {e}"))?;
                if !status.is_success() {
                    return Err(format!("{}: {}", status, v));
                }
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Commands::Write {
                content,
                session_id,
                memory_type,
                tags,
            } => {
                let client = Client::builder()
                    .default_headers(self.headers())
                    .build()
                    .map_err(|e| format!("failed to build client: {e}"))?;
                let mut body = serde_json::json!({ "content": content });
                if let Some(ref sid) = session_id {
                    body["session_id"] = serde_json::json!(sid);
                }
                if let Some(mt) = memory_type {
                    body["memory_type"] = serde_json::json!(mt);
                }
                if let Some(t) = tags {
                    body["tags"] =
                        serde_json::json!(t.split(',').map(|s| s.trim()).collect::<Vec<_>>());
                }
                let resp = client
                    .post(format!("{}/memory", self.base_url()))
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| format!("request failed: {e}"))?;
                let status = resp.status();
                let v: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("parse failed: {e}"))?;
                if !status.is_success() {
                    return Err(format!("{}: {}", status, v));
                }
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Commands::Get { chunk_id } => {
                let client = Client::builder()
                    .default_headers(self.headers())
                    .build()
                    .map_err(|e| format!("failed to build client: {e}"))?;
                let resp = client
                    .get(format!("{}/memory/{}", self.base_url(), chunk_id))
                    .send()
                    .await
                    .map_err(|e| format!("request failed: {e}"))?;
                let status = resp.status();
                let v: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("parse failed: {e}"))?;
                if !status.is_success() {
                    return Err(format!("{}: {}", status, v));
                }
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Commands::List {
                session_id,
                tags,
                limit,
                offset,
            } => {
                let client = Client::builder()
                    .default_headers(self.headers())
                    .build()
                    .map_err(|e| format!("failed to build client: {e}"))?;
                let mut url = format!("{}/memory?limit={limit}&offset={offset}", self.base_url());
                if let Some(sid) = session_id {
                    url.push_str(&format!("&session_id={sid}"));
                }
                if let Some(t) = tags {
                    url.push_str(&format!("&tags={t}"));
                }
                let resp = client
                    .get(&url)
                    .send()
                    .await
                    .map_err(|e| format!("request failed: {e}"))?;
                let status = resp.status();
                let v: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("parse failed: {e}"))?;
                if !status.is_success() {
                    return Err(format!("{}: {}", status, v));
                }
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Commands::Delete { chunk_id } => {
                let client = Client::builder()
                    .default_headers(self.headers())
                    .build()
                    .map_err(|e| format!("failed to build client: {e}"))?;
                let resp = client
                    .delete(format!("{}/memory/{}", self.base_url(), chunk_id))
                    .send()
                    .await
                    .map_err(|e| format!("request failed: {e}"))?;
                let status = resp.status();
                if status.is_success() {
                    println!("deleted {chunk_id}");
                } else {
                    let v: Value = resp
                        .json()
                        .await
                        .map_err(|e| format!("parse failed: {e}"))?;
                    return Err(format!("{}: {}", status, v));
                }
            }
            Commands::Start => {
                return self.do_start().await;
            }
            Commands::Stop => {
                return Self::do_stop();
            }
            Commands::Restart => {
                let _ = Self::do_stop();
                return self.do_start().await;
            }
            Commands::Status => {
                return Self::do_status();
            }
        }
        Ok(())
    }

    fn pid_path() -> PathBuf {
        PathBuf::from(".ragfs/ragfs.pid")
    }

    fn read_pid() -> Option<u32> {
        let path = Self::pid_path();
        let content = std::fs::read_to_string(&path).ok()?;
        content.trim().parse().ok()
    }

    pub fn write_pid(pid: u32) -> Result<(), String> {
        let path = Self::pid_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
        std::fs::write(&path, pid.to_string()).map_err(|e| format!("failed to write PID file: {e}"))
    }

    fn remove_pid() {
        let path = Self::pid_path();
        let _ = std::fs::remove_file(&path);
    }

    fn is_process_alive(pid: u32) -> bool {
        std::process::Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn send_signal(pid: u32, signal: &str) -> Result<(), String> {
        let status = std::process::Command::new("kill")
            .arg(format!("-{signal}"))
            .arg(pid.to_string())
            .status()
            .map_err(|e| format!("failed to run kill: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("kill failed (exit: {:?})", status.code()))
        }
    }

    async fn do_start(&self) -> Result<(), String> {
        if let Some(pid) = Self::read_pid() {
            if Self::is_process_alive(pid) {
                return Err(format!("daemon is already running (PID {pid})"));
            }
            eprintln!("stale PID file found, removing");
            Self::remove_pid();
        }

        // Resolve project dir to absolute path for the child
        let project_dir = if self.project_dir.is_absolute() {
            self.project_dir.clone()
        } else {
            std::env::current_dir()
                .map_err(|e| e.to_string())?
                .join(&self.project_dir)
        };

        // Spawn self as daemon child with same project dir
        let exe =
            std::env::current_exe().map_err(|e| format!("failed to get executable path: {e}"))?;
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("--daemon");
        cmd.arg("--project-dir");
        cmd.arg(&project_dir);
        cmd.current_dir(&project_dir);
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::null());
        cmd.stdin(std::process::Stdio::null());

        // Detach from parent process group (Unix-only)
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                let _ = libc::setsid();
                Ok(())
            });
        }

        let child = cmd
            .spawn()
            .map_err(|e| format!("failed to start daemon: {e}"))?;
        let pid = child.id();

        // Give it a moment to write its PID file
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;

        if Self::read_pid().is_some() {
            println!("ragfs daemon started (PID {pid})");
            Ok(())
        } else {
            // Check if child is still alive
            if Self::is_process_alive(pid) {
                println!("ragfs daemon started (PID {pid}) — waiting for PID file");
                Ok(())
            } else {
                Err("daemon failed to start".into())
            }
        }
    }

    fn do_stop() -> Result<(), String> {
        let pid = match Self::read_pid() {
            Some(pid) => pid,
            None => return Err("daemon is not running".into()),
        };

        if !Self::is_process_alive(pid) {
            eprintln!("daemon process {pid} is already dead, removing PID file");
            Self::remove_pid();
            return Ok(());
        }

        // Send SIGTERM
        Self::send_signal(pid, "TERM")?;

        // Wait for process to exit
        for _ in 0..50 {
            if !Self::is_process_alive(pid) {
                Self::remove_pid();
                println!("ragfs daemon stopped");
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        // Force kill
        eprintln!("daemon did not stop gracefully, sending SIGKILL");
        Self::send_signal(pid, "KILL")?;
        Self::remove_pid();
        println!("ragfs daemon killed");
        Ok(())
    }

    fn do_status() -> Result<(), String> {
        match Self::read_pid() {
            Some(pid) if Self::is_process_alive(pid) => {
                println!("ragfs daemon is running (PID {pid})");
            }
            Some(_) => {
                eprintln!("stale PID file found, removing");
                Self::remove_pid();
                println!("ragfs daemon is not running");
            }
            None => {
                println!("ragfs daemon is not running");
            }
        }
        Ok(())
    }

    #[cfg(feature = "mcp")]
    #[allow(unused_variables)]
    async fn do_mcp(transport: &str, url: Option<&str>) -> Result<(), String> {
        use crate::api::{AppState, Metrics, RateLimiter};
        use crate::config::Config;
        use crate::ingest::IngestPipeline;
        use crate::mcp::McpRouter;
        use crate::retrieval::RetrievalEngine;
        use crate::storage::{TantivyStorage, TurboVecStorage};
        use mcp_server::{router::RouterService, ByteTransport, Server};
        use ragfs_core::Embedder;
        use std::path::PathBuf;
        use std::sync::Arc;

        let config = Config::load().map_err(|e| format!("config load failed: {e}"))?;
        let config = Arc::new(config);

        let turbovec_path = config
            .turbovec_index_path
            .clone()
            .map(|p: PathBuf| {
                let p_str = p.to_string_lossy();
                if p_str.ends_with('/') {
                    p
                } else {
                    PathBuf::from(format!("{}/", p_str))
                }
            })
            .unwrap_or_else(|| PathBuf::from(".ragfs/turbovec-index/"));
        let index_file = turbovec_path.join("index.tvim");
        let turbovec: Arc<TurboVecStorage> = if index_file.exists() {
            Arc::new(
                TurboVecStorage::load(&index_file)
                    .map_err(|e| format!("failed to load turbovec: {e}"))?
                    .with_path(index_file.clone()),
            )
        } else {
            std::fs::create_dir_all(&turbovec_path)
                .map_err(|e| format!("failed to create turbovec dir: {e}"))?;
            Arc::new(
                TurboVecStorage::new(config.vector_dimension, 4)
                    .map_err(|e| format!("failed to create turbovec: {e}"))?
                    .with_path(index_file.clone()),
            )
        };

        #[cfg(feature = "local-embedding")]
        let embedder: Arc<dyn Embedder> = {
            Arc::new(
                crate::embedder::local::build_local_embedder(config.vector_dimension)
                    .await
                    .map_err(|e| format!("failed to initialize local embedder: {e}"))?,
            )
        };

        #[cfg(not(feature = "local-embedding"))]
        let embedder: Arc<dyn Embedder> = if config.llm_api_key.is_empty() {
            Arc::new(crate::llm::NoopEmbedder)
        } else {
            use crate::embedder::{ApiEmbedder, BatchEmbedder};
            use crate::llm::cache::EmbeddingCache;
            use crate::llm::LlmConfig;
            let api = ApiEmbedder::new(LlmConfig::from(config.as_ref().clone()));
            let batched = BatchEmbedder::new(
                api,
                config.embed_batch_size,
                std::time::Duration::from_millis(config.embed_batch_timeout_ms),
            );
            Arc::new(EmbeddingCache::new(
                Arc::new(batched),
                config.embedding_cache_size,
            ))
        };

        let tantivy_path = turbovec_path.join("tantivy-index");
        let tantivy: Arc<TantivyStorage> = Arc::new(
            TantivyStorage::new(&tantivy_path)
                .map_err(|e| format!("failed to create tantivy: {e}"))?,
        );

        let pipeline = Arc::new(IngestPipeline::new(
            turbovec.clone(),
            tantivy.clone(),
            embedder.clone(),
            config.clone(),
        ));

        // Rehydrate turbovec metadata from tantivy after disk load.
        match pipeline.rehydrate_dense_from_sparse(10_000).await {
            Ok(0) => tracing::info!("cli-mcp: no chunks to rehydrate"),
            Ok(n) => tracing::info!("cli-mcp: rehydrated {n} chunks"),
            Err(e) => tracing::warn!("cli-mcp: rehydrate failed: {e}"),
        }

        let retrieval = RetrievalEngine::new(turbovec.clone(), tantivy.clone());

        let rate_limiter = Arc::new(RateLimiter::new(
            config.rate_limit_max_requests,
            config.rate_limit_window_secs,
        ));
        let metrics = Arc::new(Metrics::new());

        let app_state = Arc::new(AppState {
            config: config.clone(),
            retrieval,
            embedder,
            pipeline,
            rate_limiter,
            metrics,
            api_key: config.api_key.clone(),
        });

        match transport {
            "stdio" => {
                let router = McpRouter::new(app_state);
                let server = Server::new(RouterService(router));
                let transport = ByteTransport::new(tokio::io::stdin(), tokio::io::stdout());
                server
                    .run(transport)
                    .await
                    .map_err(|e| format!("mcp server error: {e}"))?;
            }
            "http" => {
                return Err("HTTP transport not yet implemented; use stdio".into());
            }
            _ => {
                return Err(format!(
                    "unknown transport '{}' (expected 'stdio' or 'http')",
                    transport
                ));
            }
        }

        Ok(())
    }

    #[cfg(not(feature = "mcp"))]
    async fn do_mcp(_transport: &str, _url: Option<&str>) -> Result<(), String> {
        Err("mcp feature not enabled (build with --features mcp)".into())
    }
}
