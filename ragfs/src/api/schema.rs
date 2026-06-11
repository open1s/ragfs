use axum::Json;
use serde_json::Value;

pub async fn schema_handler() -> Json<Value> {
    Json(serde_json::json!([
        {
            "name": "memory_retrieve",
            "description": "Search the user's code and document memory using natural language. Returns relevant chunks ranked by relevance.",
            "method": "POST",
            "path": "/retrieve",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query"
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Optional session ID to scope the search"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter results to chunks that have ALL of these tags"
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "memory_write",
            "description": "Store a new memory entry. Content is automatically embedded and indexed for future retrieval.",
            "method": "POST",
            "path": "/memory",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The memory content to store"
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Optional session ID for multi-turn conversations"
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": ["note", "fact"],
                        "description": "Type of memory"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional tags for filtering"
                    }
                },
                "required": ["content"]
            }
        }
    ]))
}
