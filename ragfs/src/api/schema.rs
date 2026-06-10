use axum::Json;
use serde_json::Value;

pub async fn schema_handler() -> Json<Value> {
    Json(serde_json::json!({
        "name": "memory_retrieve",
        "description": "Search the user's code and document memory using natural language. Returns relevant chunks ranked by relevance.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query"
                }
            },
            "required": ["query"]
        }
    }))
}
