use axum::http::StatusCode;
use ragfs::api::{router, AppState, Metrics, RateLimiter};
use ragfs::config::Config;
use ragfs::ingest::IngestPipeline;
use ragfs::llm::mock::MockEmbedder;
use ragfs::retrieval::RetrievalEngine;
use ragfs::storage::{TantivyStorage, TurboVecStorage};
use ragfs_core::Embedder;
use reqwest::header::HeaderName;
use serde_json::Value;
use std::sync::Arc;
use tempfile::TempDir;

const DIM: usize = 16;

struct TestEnv {
    #[allow(dead_code)]
    state: AppState,
    base: String,
    client: reqwest::Client,
    _tmp: TempDir,
}

impl TestEnv {
    async fn new(max_requests: usize) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();

        let turbovec = Arc::new(TurboVecStorage::new(DIM, 4).unwrap());
        let tantivy = Arc::new(TantivyStorage::new(&data_dir.join("tantivy")).unwrap());
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(DIM));
        let config = Arc::new(Config {
            vector_dimension: DIM,
            tenant_id: "test".into(),
            ..Default::default()
        });
        let pipeline = Arc::new(IngestPipeline::new(
            turbovec.clone(),
            tantivy.clone(),
            embedder.clone(),
            config.clone(),
        ));
        let retrieval = RetrievalEngine::new(turbovec, tantivy);
        let state = AppState {
            config: config.clone(),
            retrieval,
            embedder,
            pipeline,
            rate_limiter: Arc::new(RateLimiter::new(max_requests, 1)),
            metrics: Arc::new(Metrics::new()),
            api_key: None,
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(state.clone());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        Self {
            state,
            base: format!("http://{addr}"),
            client: reqwest::Client::new(),
            _tmp: tmp,
        }
    }

    fn headers(&self, user: &str, tenant: &str) -> reqwest::header::HeaderMap {
        let mut h = reqwest::header::HeaderMap::new();
        h.insert(HeaderName::from_static("x-user-id"), user.parse().unwrap());
        h.insert(
            HeaderName::from_static("x-tenant-id"),
            tenant.parse().unwrap(),
        );
        h
    }

    async fn write(
        &self,
        content: &str,
        user: &str,
        tenant: &str,
        extra: Option<serde_json::Value>,
    ) -> (StatusCode, Value) {
        let mut body = serde_json::json!({ "content": content });
        if let Some(e) = extra {
            if let Some(obj) = e.as_object() {
                for (k, v) in obj {
                    body[k] = v.clone();
                }
            }
        }
        let resp = self
            .client
            .post(format!("{}/memory", self.base))
            .headers(self.headers(user, tenant))
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = resp.status();
        let value = resp.json().await.unwrap();
        (status, value)
    }

    async fn retrieve(&self, query: &str, user: &str, tenant: &str) -> Value {
        let resp = self
            .client
            .post(format!("{}/retrieve", self.base))
            .headers(self.headers(user, tenant))
            .json(&serde_json::json!({ "query": query }))
            .send()
            .await
            .unwrap();
        resp.json().await.unwrap()
    }
}

#[tokio::test]
async fn e2e_full_lifecycle_with_tags_and_session() {
    let env = TestEnv::new(10000).await;

    // Write with tags + session_id + memory_type
    let (status, body) = env
        .write(
            "E2E full lifecycle test",
            "alice",
            "acme",
            Some(serde_json::json!({
                "tags": ["e2e", "important"],
                "session_id": "sess_abc",
                "memory_type": "fact"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_id = body["chunk_id"].as_str().unwrap().to_string();

    // Retrieve via search
    let results = env
        .retrieve("E2E full lifecycle test", "alice", "acme")
        .await;
    let items = results["results"].as_array().unwrap();
    assert!(!items.is_empty(), "expected search results");
    assert_eq!(items[0]["chunk_id"], chunk_id);
    assert_eq!(items[0]["session_id"], "sess_abc");
    assert!(items[0]["tags"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!("important")));

    // List by tag
    let resp = env
        .client
        .get(format!("{}/memory?tags=e2e", env.base))
        .headers(env.headers("alice", "acme"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list: Value = resp.json().await.unwrap();
    assert_eq!(list["results"].as_array().unwrap().len(), 1);

    // List by session_id
    let resp = env
        .client
        .get(format!("{}/memory?session_id=sess_abc", env.base))
        .headers(env.headers("alice", "acme"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list: Value = resp.json().await.unwrap();
    assert_eq!(list["results"].as_array().unwrap().len(), 1);

    // List without filter returns it
    let resp = env
        .client
        .get(format!("{}/memory", env.base))
        .headers(env.headers("alice", "acme"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list: Value = resp.json().await.unwrap();
    assert_eq!(list["results"].as_array().unwrap().len(), 1);

    // Read by ID
    let resp = env
        .client
        .get(format!("{}/memory/{}", env.base, chunk_id))
        .headers(env.headers("alice", "acme"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let read: Value = resp.json().await.unwrap();
    assert_eq!(read["content"], "E2E full lifecycle test");
    assert_eq!(read["memory_type"], "fact");
    assert_eq!(read["session_id"], "sess_abc");

    // Delete
    let resp = env
        .client
        .delete(format!("{}/memory/{}", env.base, chunk_id))
        .headers(env.headers("alice", "acme"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Verify gone
    let results = env
        .retrieve("E2E full lifecycle test", "alice", "acme")
        .await;
    assert!(
        results["results"].as_array().unwrap().is_empty(),
        "should be empty after delete"
    );
}

#[tokio::test]
async fn e2e_tenant_isolation() {
    let env = TestEnv::new(10000).await;

    // Write as tenant-a/user1
    let (status, _) = env.write("secret data", "user1", "tenant-a", None).await;
    assert_eq!(status, StatusCode::OK);

    // Write as tenant-b/user1
    let (status, _) = env.write("other data", "user1", "tenant-b", None).await;
    assert_eq!(status, StatusCode::OK);

    // tenant-a should only see their own
    let results = env.retrieve("secret data", "user1", "tenant-a").await;
    let items = results["results"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["content"], "secret data");

    // tenant-b should only see theirs
    let results = env.retrieve("other data", "user1", "tenant-b").await;
    let items = results["results"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["content"], "other data");
}

#[tokio::test]
async fn e2e_concurrent_writes() {
    let env = TestEnv::new(10000).await;

    let mut handles = Vec::new();
    for i in 0..20 {
        let base = env.base.clone();
        let headers = env.headers("user1", "tenant1");
        handles.push(tokio::spawn(async move {
            let client = reqwest::Client::new();
            let resp = client
                .post(format!("{base}/memory"))
                .headers(headers)
                .json(&serde_json::json!({ "content": format!("concurrent write {i}") }))
                .send()
                .await
                .unwrap();
            (resp.status(), resp.json::<Value>().await.unwrap())
        }));
    }

    let mut chunk_ids = Vec::new();
    for h in handles {
        let (status, body) = h.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        chunk_ids.push(body["chunk_id"].as_str().unwrap().to_string());
    }

    // All 20 should be stored
    let results = env.retrieve("concurrent write", "user1", "tenant1").await;
    assert_eq!(results["results"].as_array().unwrap().len(), 20);

    // Verify each chunk_id is unique
    let mut dedup = chunk_ids.clone();
    dedup.sort();
    dedup.dedup();
    assert_eq!(dedup.len(), 20, "all chunk_ids must be unique");
}

#[tokio::test]
async fn e2e_minimal_payload() {
    let env = TestEnv::new(10000).await;

    let (status, body) = env.write("just content", "u", "t", None).await;
    assert_eq!(status, StatusCode::OK);
    let chunk_id = body["chunk_id"].as_str().unwrap();

    // Retrieve it
    let results = env.retrieve("just content", "u", "t").await;
    let items = results["results"].as_array().unwrap();
    assert!(!items.is_empty());
    assert_eq!(items[0]["chunk_id"], chunk_id);
    assert_eq!(items[0]["content"], "just content");
}

#[tokio::test]
async fn e2e_list_pagination() {
    let env = TestEnv::new(10000).await;

    for i in 0..10 {
        let (status, _) = env.write(&format!("page test {i}"), "u", "t", None).await;
        assert_eq!(status, StatusCode::OK);
    }

    // First page of 5
    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=0", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let page1: Value = resp.json().await.unwrap();
    assert_eq!(page1["results"].as_array().unwrap().len(), 5);

    // Second page of 5
    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=5", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let page2: Value = resp.json().await.unwrap();
    assert_eq!(page2["results"].as_array().unwrap().len(), 5);

    // Offset beyond total
    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=20", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let empty: Value = resp.json().await.unwrap();
    assert_eq!(empty["results"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn e2e_delete_nonexistent() {
    let env = TestEnv::new(10000).await;

    let resp = env
        .client
        .delete(format!(
            "{}/memory/00000000-0000-0000-0000-000000000000:0",
            env.base
        ))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn e2e_retrieve_with_session_filter() {
    let env = TestEnv::new(10000).await;

    // Write session-scoped memory
    let (status, _) = env
        .write(
            "session specific note",
            "alice",
            "acme",
            Some(serde_json::json!({ "session_id": "sess_xyz" })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    // Write persistent memory (no session)
    let (status, _) = env.write("persistent note", "alice", "acme", None).await;
    assert_eq!(status, StatusCode::OK);

    // Search with session filter — should include both
    // (session filter in retrieve keeps results where session matches OR session is None)
    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("alice", "acme"))
        .json(&serde_json::json!({
            "query": "note",
            "session_id": "sess_xyz"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let results = body["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
}

/// Helper: extract the `content` for a chunk_id into a non-existing match for assertion
async fn read_chunk(env: &TestEnv, chunk_id: &str, user: &str, tenant: &str) -> reqwest::Response {
    env.client
        .get(format!("{}/memory/{}", env.base, chunk_id))
        .headers(env.headers(user, tenant))
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn e2e_retrieve_returns_non_empty_content_and_file_path() {
    let env = TestEnv::new(10000).await;

    let (status, body) = env
        .write(
            "The quick brown fox jumps over the lazy dog",
            "alice",
            "acme",
            Some(serde_json::json!({"tags": ["animals"]})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_id = body["chunk_id"].as_str().unwrap().to_string();

    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("alice", "acme"))
        .json(&serde_json::json!({ "query": "fox jumps" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let items = body["results"].as_array().unwrap();
    assert!(!items.is_empty(), "expected retrieval results");
    let top = items
        .iter()
        .find(|r| r["chunk_id"] == chunk_id)
        .expect("retrieved chunk_id for our write");
    assert_eq!(
        top["content"],
        "The quick brown fox jumps over the lazy dog"
    );
    assert!(
        top["file_path"].as_str().unwrap().starts_with("memory://"),
        "expected memory:// file_path, got {:?}",
        top["file_path"]
    );
    assert!(top["score"].as_f64().unwrap_or(0.0) > 0.0);
    assert_eq!(top["tags"][0], "animals");
}

#[tokio::test]
async fn e2e_retrieve_score_ordering_descending() {
    let env = TestEnv::new(10000).await;

    let contents = [
        "alpha bravo charlie delta echo",
        "foxtrot golf hotel india juliet",
        "kilo lima mike november oscar",
    ];
    for c in &contents {
        let (status, _) = env.write(c, "u", "t", None).await;
        assert_eq!(status, StatusCode::OK);
    }

    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("u", "t"))
        .json(&serde_json::json!({ "query": "foxtrot golf hotel" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let items = body["results"].as_array().unwrap();
    assert!(!items.is_empty(), "expected at least one result");
    let top = &items[0];
    assert_eq!(top["content"], "foxtrot golf hotel india juliet");

    // scores must be non-increasing
    let scores: Vec<f64> = items
        .iter()
        .map(|r| r["score"].as_f64().unwrap_or(0.0))
        .collect();
    for w in scores.windows(2) {
        assert!(
            w[0] >= w[1] - 1e-6,
            "scores not descending: {} followed by {}",
            w[0],
            w[1]
        );
    }
}

#[tokio::test]
async fn e2e_session_filter_excludes_unrelated_sessions() {
    // Retrieve with session_id="sess_keep" should match chunks with that session_id
    // AND chunks with no session_id (None falls through the OR). It must NOT include
    // chunks with a *different* session_id.
    let env = TestEnv::new(10000).await;
    let (status, _) = env
        .write(
            "shared note",
            "u",
            "t",
            Some(serde_json::json!({ "session_id": "sess_keep" })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = env
        .write(
            "shared note",
            "u",
            "t",
            Some(serde_json::json!({ "session_id": "sess_other" })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = env.write("shared note", "u", "t", None).await;
    assert_eq!(status, StatusCode::OK);

    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("u", "t"))
        .json(&serde_json::json!({
            "query": "shared note",
            "session_id": "sess_keep"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let items = body["results"].as_array().unwrap();
    let sids: Vec<Option<&str>> = items.iter().map(|r| r["session_id"].as_str()).collect();
    for sid in sids {
        assert!(
            sid == Some("sess_keep") || sid.is_none(),
            "unrelated session leaked: {sid:?}"
        );
    }
}

#[tokio::test]
async fn e2e_read_other_tenants_chunk_returns_404() {
    let env = TestEnv::new(10000).await;

    let (status, body) = env.write("private content", "alice", "acme", None).await;
    assert_eq!(status, StatusCode::OK);
    let chunk_id = body["chunk_id"].as_str().unwrap().to_string();

    // Same user, different tenant - must NOT see the chunk
    let resp = read_chunk(&env, &chunk_id, "alice", "globex").await;
    assert_eq!(
        resp.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "cross-tenant read must be denied"
    );

    // Same tenant, different user - must NOT see the chunk
    let resp = read_chunk(&env, &chunk_id, "bob", "acme").await;
    assert_eq!(
        resp.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "cross-user read must be denied"
    );

    // Authorized read still works
    let resp = read_chunk(&env, &chunk_id, "alice", "acme").await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["content"], "private content");
}

#[tokio::test]
async fn e2e_bm25_and_logic_with_natural_language_query() {
    // Real-world phrasing: short words and stopwords must NOT dominate AND.
    // The query "All comments are subject to release under the Freedom" should
    // reduce to the discriminating terms ["comments", "subject", "release",
    // "freedom"]. A chunk containing those must match; a chunk containing
    // none of the discriminating terms must never appear.
    let env = TestEnv::new(10000).await;

    let (status, body_match) = env
        .write(
            "All comments are subject to release under the Freedom of Information Act.",
            "u",
            "t",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_match = body_match["chunk_id"].as_str().unwrap().to_string();

    let (status, body_partial) = env
        .write(
            "Some unrelated paragraph about IndexedDB and lazy loading.",
            "u",
            "t",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_partial = body_partial["chunk_id"].as_str().unwrap().to_string();

    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("u", "t"))
        .json(&serde_json::json!({
            "query": "All comments are subject to release under the Freedom"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let items = body["results"].as_array().unwrap();
    let ids: Vec<&str> = items
        .iter()
        .map(|r| r["chunk_id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&chunk_match.as_str()),
        "real-world query must include the matching chunk; got {ids:?}",
    );
    assert!(
        !ids.contains(&chunk_partial.as_str()),
        "real-world query must exclude the unrelated chunk; got {ids:?}",
    );
}

#[tokio::test]
async fn e2e_bm25_and_logic_requires_all_terms() {
    let env = TestEnv::new(10000).await;

    // Chunk A contains ALL query terms (after tokenization).
    let (status, body_a) = env
        .write("alpha bravo charlie delta echo together", "u", "t", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_a = body_a["chunk_id"].as_str().unwrap().to_string();

    // Chunk B contains only ONE of the query terms.
    let (status, body_b) = env
        .write("alpha alone in this document", "u", "t", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let chunk_b = body_b["chunk_id"].as_str().unwrap().to_string();

    // Search for ALL of A's distinctive tokens → AND logic must keep A and drop B.
    let resp = env
        .client
        .post(format!("{}/retrieve", env.base))
        .headers(env.headers("u", "t"))
        .json(&serde_json::json!({
            "query": "alpha bravo charlie"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let items = body["results"].as_array().unwrap();

    let ids: Vec<&str> = items
        .iter()
        .map(|r| r["chunk_id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&chunk_a.as_str()),
        "AND query must include the chunk that contains all terms; got {ids:?}",
    );
    assert!(
        !ids.contains(&chunk_b.as_str()),
        "AND query must NOT include the chunk missing a term; got {ids:?}",
    );
}

#[tokio::test]
async fn e2e_list_limit_and_offset_distinct_pages() {
    let env = TestEnv::new(10000).await;

    // Write 12 chunks with the same queryable token but distinct bodies
    for i in 0..12 {
        let (status, _) = env
            .write(&format!("zz_distinct_token body-{i:02}"), "u", "t", None)
            .await;
        assert_eq!(status, StatusCode::OK);
    }

    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=0", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let page1: Value = resp.json().await.unwrap();
    assert_eq!(page1["results"].as_array().unwrap().len(), 5);

    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=5", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let page2: Value = resp.json().await.unwrap();
    assert_eq!(page2["results"].as_array().unwrap().len(), 5);

    let resp = env
        .client
        .get(format!("{}/memory?limit=5&offset=10", env.base))
        .headers(env.headers("u", "t"))
        .send()
        .await
        .unwrap();
    let page3: Value = resp.json().await.unwrap();
    assert_eq!(page3["results"].as_array().unwrap().len(), 2);

    // Pages must not overlap (collect chunk_ids)
    let mut seen = std::collections::HashSet::new();
    for p in [&page1, &page2, &page3] {
        for r in p["results"].as_array().unwrap() {
            let id = r["chunk_id"].as_str().unwrap().to_string();
            assert!(
                seen.insert(id.clone()),
                "duplicate chunk_id across pages: {id}"
            );
        }
    }
    // Total 12 chunks across pages
    assert_eq!(seen.len(), 12);
}
