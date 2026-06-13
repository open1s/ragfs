use crate::api::AppState;
use axum::extract::State as AxumState;
use axum::routing::post;
use axum::Json;
use mcp_server::router::{CapabilitiesBuilder, RouterService};
use mcp_server::Router;
use mcp_spec::content::Content;
use mcp_spec::handler::{PromptError, ResourceError, ToolError};
use mcp_spec::protocol::{JsonRpcRequest, ServerCapabilities};
use mcp_spec::resource::Resource;
use mcp_spec::tool::Tool;
use ragfs_core::{ChunkId, SearchFilter, Storage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tower_service::Service;

#[derive(Clone)]
pub struct McpRouter {
    state: Arc<AppState>,
}

impl McpRouter {
    pub fn new(state: Arc<AppState>) -> Self {
        Self { state }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RetrieveInput {
    pub query: String,
    pub session_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default = "default_top_n")]
    pub top_n: usize,
}

fn default_top_n() -> usize {
    10
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WriteInput {
    pub content: String,
    pub session_id: Option<String>,
    pub memory_type: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ListInput {
    pub limit: Option<usize>,
    pub offset: Option<usize>,
    pub tags: Option<String>,
    pub session_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct GetInput {
    pub chunk_id: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DeleteInput {
    pub chunk_id: String,
}

impl Router for McpRouter {
    fn name(&self) -> String {
        "ragfs".into()
    }

    fn instructions(&self) -> String {
        "Memory RAG tool server — store and retrieve code/document memory.".into()
    }

    fn capabilities(&self) -> ServerCapabilities {
        CapabilitiesBuilder::new().with_tools(false).build()
    }

    fn list_tools(&self) -> Vec<Tool> {
        vec![
            Tool::new(
                "memory_retrieve",
                "Search the user's code and document memory using natural language.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Natural language search query" },
                        "session_id": { "type": "string" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "top_n": { "type": "number", "default": 10 }
                    },
                    "required": ["query"]
                }),
            ),
            Tool::new(
                "memory_write",
                "Store a new memory entry.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "content": { "type": "string", "description": "Content to store" },
                        "session_id": { "type": "string" },
                        "memory_type": { "type": "string", "enum": ["note", "fact"] },
                        "tags": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["content"]
                }),
            ),
            Tool::new(
                "memory_list",
                "List stored memories.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "limit": { "type": "number", "default": 50 },
                        "offset": { "type": "number", "default": 0 },
                        "tags": { "type": "string" },
                        "session_id": { "type": "string" }
                    }
                }),
            ),
            Tool::new(
                "memory_get",
                "Get a memory entry by ID.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "chunk_id": { "type": "string" }
                    },
                    "required": ["chunk_id"]
                }),
            ),
            Tool::new(
                "memory_delete",
                "Delete a memory entry by ID.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "chunk_id": { "type": "string" }
                    },
                    "required": ["chunk_id"]
                }),
            ),
        ]
    }

    fn call_tool(
        &self,
        tool_name: &str,
        arguments: Value,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Content>, ToolError>> + Send + 'static>> {
        let state = self.state.clone();
        let name = tool_name.to_string();

        Box::pin(async move {
            match name.as_str() {
                "memory_retrieve" => {
                    let input: RetrieveInput = serde_json::from_value(arguments)
                        .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

                    let filter = SearchFilter {
                        tenant_id: state.config.tenant_id.clone(),
                        user_id: state.config.user_id.clone(),
                        session_id: input.session_id.clone(),
                        expired: false,
                    };

                    let query_vector = match state.embedder.embed(&input.query).await {
                        Ok(v) => v,
                        Err(_) => vec![0.0; state.embedder.dimension()],
                    };

                    let limit = input.top_n.min(100);

                    let results = state
                        .retrieval
                        .retrieve(
                            &query_vector,
                            &input.query,
                            &filter,
                            input.session_id.as_deref(),
                            limit,
                        )
                        .await
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    let text = serde_json::to_string_pretty(&results)
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    Ok(vec![Content::text(text)])
                }
                "memory_write" => {
                    let input: WriteInput = serde_json::from_value(arguments)
                        .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

                    let chunk = ragfs_core::Chunk::new(
                        uuid::Uuid::new_v4(),
                        0,
                        input.content.clone(),
                        ragfs_core::ChunkMetadata::new(
                            state.config.tenant_id.clone(),
                            state.config.user_id.clone(),
                            String::new(),
                            input.session_id.clone(),
                            86400 * 30,
                        ),
                    );

                    let vector: Vec<f32> = match state.embedder.embed(&input.content).await {
                        Ok(v) => v,
                        Err(_) => vec![0.0; state.embedder.dimension()],
                    };

                    Storage::upsert_chunk(&*state.pipeline.dense, &chunk, &vector)
                        .await
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    Ok(vec![Content::text(format!(
                        r#"{{"chunk_id": "{}"}}"#,
                        chunk.id
                    ))])
                }
                "memory_list" => {
                    let input: ListInput = serde_json::from_value(arguments)
                        .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

                    let filter = SearchFilter {
                        tenant_id: state.config.tenant_id.clone(),
                        user_id: state.config.user_id.clone(),
                        session_id: input.session_id.clone(),
                        expired: false,
                    };

                    let tags: Vec<String> = input
                        .tags
                        .as_ref()
                        .map(|s: &String| {
                            s.split(',').map(|t: &str| t.trim().to_string()).collect()
                        })
                        .unwrap_or_default();

                    let chunks = Storage::list_chunks(
                        &*state.pipeline.dense,
                        &filter,
                        &tags,
                        input.limit.unwrap_or(50),
                        input.offset.unwrap_or(0),
                    )
                    .await
                    .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    let text = serde_json::to_string_pretty(&chunks)
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    Ok(vec![Content::text(text)])
                }
                "memory_get" => {
                    let input: GetInput = serde_json::from_value(arguments)
                        .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

                    let chunk_id = ChunkId::from_str_opt(&input.chunk_id)
                        .ok_or_else(|| ToolError::InvalidParameters("invalid chunk_id".into()))?;

                    let chunk = Storage::get_chunk(&*state.pipeline.dense, &chunk_id)
                        .await
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?
                        .ok_or_else(|| ToolError::NotFound("chunk not found".into()))?;

                    if chunk.metadata.tenant_id != state.config.tenant_id
                        || chunk.metadata.user_id != state.config.user_id
                    {
                        return Err(ToolError::NotFound("chunk not found".into()));
                    }

                    let text = serde_json::to_string_pretty(&chunk)
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    Ok(vec![Content::text(text)])
                }
                "memory_delete" => {
                    let input: DeleteInput = serde_json::from_value(arguments)
                        .map_err(|e| ToolError::InvalidParameters(e.to_string()))?;

                    let chunk_id = ChunkId::from_str_opt(&input.chunk_id)
                        .ok_or_else(|| ToolError::InvalidParameters("invalid chunk_id".into()))?;

                    let chunk = Storage::get_chunk(&*state.pipeline.dense, &chunk_id)
                        .await
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?
                        .ok_or_else(|| ToolError::NotFound("chunk not found".into()))?;

                    if chunk.metadata.tenant_id != state.config.tenant_id
                        || chunk.metadata.user_id != state.config.user_id
                    {
                        return Err(ToolError::NotFound("chunk not found".into()));
                    }

                    let mut updated_chunk = chunk;
                    updated_chunk.metadata.expires_at = chrono::Utc::now().timestamp();

                    let vector: Vec<f32> = match state.embedder.embed(&updated_chunk.content).await
                    {
                        Ok(v) => v,
                        Err(_) => vec![0.0; state.embedder.dimension()],
                    };

                    Storage::upsert_chunk(&*state.pipeline.dense, &updated_chunk, &vector)
                        .await
                        .map_err(|e| ToolError::ExecutionError(e.to_string()))?;

                    Ok(vec![Content::text(r#"{"status": "deleted"}"#)])
                }
                _ => Err(ToolError::NotFound(format!("tool '{}' not found", name))),
            }
        })
    }

    fn list_resources(&self) -> Vec<Resource> {
        vec![]
    }

    fn read_resource(
        &self,
        _uri: &str,
    ) -> Pin<Box<dyn Future<Output = Result<String, ResourceError>> + Send + 'static>> {
        Box::pin(async move { Err(ResourceError::NotFound("no resources available".into())) })
    }

    fn list_prompts(&self) -> Vec<mcp_spec::prompt::Prompt> {
        vec![]
    }

    fn get_prompt(
        &self,
        _prompt_name: &str,
    ) -> Pin<Box<dyn Future<Output = Result<String, PromptError>> + Send + 'static>> {
        Box::pin(async move { Err(PromptError::NotFound("no prompts available".into())) })
    }
}

/// Start an MCP HTTP server on the given port.
/// Accepts JSON-RPC via POST /mcp, processes through the Router, returns JSON-RPC response.
pub async fn run_mcp_http(state: Arc<AppState>, listen_addr: &str) -> crate::Result<()> {
    let router = axum::Router::new()
        .route("/mcp", post(handle_mcp_rpc))
        .with_state(state);

    let addr: std::net::SocketAddr = listen_addr
        .parse()
        .map_err(|e| ragfs_core::RagfsError::Config(format!("invalid MCP listen addr: {e}")))?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| ragfs_core::RagfsError::Storage(format!("MCP bind failed: {e}")))?;
    tracing::info!("MCP HTTP server listening on http://{addr}/mcp");

    axum::serve(listener, router)
        .await
        .map_err(|e| ragfs_core::RagfsError::Storage(format!("MCP server error: {e}")))?;

    Ok(())
}

async fn handle_mcp_rpc(
    AxumState(state): AxumState<Arc<AppState>>,
    Json(req): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let router = McpRouter::new(state);
    let mut service = RouterService(router);

    match serde_json::from_value::<JsonRpcRequest>(req) {
        Ok(request) => {
            let resp = service.call(request).await;
            match resp {
                Ok(response) => Json(serde_json::to_value(response).unwrap_or_default()),
                Err(e) => Json(serde_json::json!({
                    "jsonrpc": "2.0",
                    "error": { "code": -32603, "message": e.to_string() },
                    "id": null
                })),
            }
        }
        Err(_) => Json(serde_json::json!({
            "jsonrpc": "2.0",
            "error": { "code": -32700, "message": "parse error" },
            "id": null
        })),
    }
}
