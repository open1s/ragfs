use clap::{Parser, Subcommand};
use reqwest::Client;
use serde_json::Value;

#[derive(Parser)]
#[command(name = "ragfs", about = "Memory RAG sidecar — CLI + daemon")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[arg(long, default_value = "http://127.0.0.1:9876", env = "RAGFS_ADDR")]
    pub addr: String,

    #[arg(long, default_value = "default", env = "RAGFS_TENANT")]
    pub tenant: String,

    #[arg(long, default_value = "default", env = "RAGFS_USER")]
    pub user: String,

    #[arg(long, env = "RAGFS_API_KEY")]
    pub api_key: Option<String>,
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
        let indexing_dir = std::path::PathBuf::from(".indexing");
        let config_path = indexing_dir.join("config.toml");

        if config_path.exists() {
            return Err(format!("{} already exists, not overwriting", config_path.display()));
        }

        let watched_paths: Vec<String> = match paths {
            Some(p) => p.to_vec(),
            None => vec![".".to_string()],
        };

        let config_content = format!(
            r#"# Ragfs configuration
# This file overrides ~/.config/ragfs/config.toml

watched_paths = [{paths}]
"#,
            paths = watched_paths.iter().map(|p| format!(r#""{}""#, p)).collect::<Vec<_>>().join(", ")
        );

        std::fs::create_dir_all(&indexing_dir)
            .map_err(|e| format!("failed to create {}: {}", indexing_dir.display(), e))?;
        std::fs::write(&config_path, config_content)
            .map_err(|e| format!("failed to write {}: {}", config_path.display(), e))?;

        println!("Created {}", config_path.display());
        println!("Run 'ragfs' to start the daemon in this directory.");
        Ok(())
    }

    pub async fn run(&self, cmd: &Commands) -> Result<(), String> {
        match cmd {
            Commands::Init { paths } => {
                return Self::do_init(paths.as_deref());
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
        }
        Ok(())
    }
}
