use async_trait::async_trait;
use ragfs_core::{
    Bm25Result, Chunk, ChunkId, RagfsError as Error, Result, SearchFilter, Storage,
};
use std::path::Path;
use std::sync::Arc;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Schema, STORED, TEXT, Field, Value};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument};
use tokio::sync::RwLock;

pub struct TantivyStorage {
    index: Index,
    writer: Arc<RwLock<IndexWriter>>,
    reader: IndexReader,
    #[allow(dead_code)]
    schema: Schema,
    index_path: std::path::PathBuf,
    id_field: Field,
    content_field: Field,
    file_path_field: Field,
    tenant_id_field: Field,
    user_id_field: Field,
    timestamp_field: Field,
    expires_at_field: Field,
    session_id_field: Field,
    memory_type_field: Field,
}

impl TantivyStorage {
    pub fn new(index_path: &Path) -> Result<Self> {
        std::fs::create_dir_all(index_path).map_err(|e| Error::Storage(e.to_string()))?;

        let mut schema_builder = Schema::builder();
        let id_field = schema_builder.add_text_field("id", TEXT | STORED);
        let content_field = schema_builder.add_text_field("content", TEXT | STORED);
        let file_path_field = schema_builder.add_text_field("file_path", TEXT | STORED);
        let tenant_id_field = schema_builder.add_text_field("tenant_id", TEXT | STORED);
        let user_id_field = schema_builder.add_text_field("user_id", TEXT | STORED);
        let timestamp_field = schema_builder.add_text_field("timestamp", STORED);
        let expires_at_field = schema_builder.add_text_field("expires_at", STORED);
        let session_id_field = schema_builder.add_text_field("session_id", STORED);
        let memory_type_field = schema_builder.add_text_field("memory_type", STORED);
        let schema = schema_builder.build();

        let index = if index_path.join("meta.json").exists() {
            Index::open_in_dir(index_path).map_err(|e| Error::Storage(e.to_string()))?
        } else {
            Index::create_in_dir(index_path, schema.clone())
                .map_err(|e| Error::Storage(e.to_string()))?
        };

        let writer = index
            .writer(50_000_000)
            .map_err(|e| Error::Storage(e.to_string()))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()
            .map_err(|e: tantivy::TantivyError| Error::Storage(e.to_string()))?;

        Ok(Self {
            index,
            writer: Arc::new(RwLock::new(writer)),
            reader,
            schema,
            index_path: index_path.to_path_buf(),
            id_field,
            content_field,
            file_path_field,
            tenant_id_field,
            user_id_field,
            timestamp_field,
            expires_at_field,
            session_id_field,
            memory_type_field,
        })
    }

    pub fn get_index_path(&self) -> &std::path::Path {
        &self.index_path
    }
}

#[async_trait]
impl Storage for TantivyStorage {
    async fn upsert_chunk(&self, chunk: &Chunk, _vector: &[f32]) -> Result<()> {
        let id_str = chunk.id.to_string();
        let mut writer = self.writer.write().await;

        let term = tantivy::Term::from_field_text(self.id_field, &id_str);
        writer.delete_term(term);

        let mut doc = TantivyDocument::default();
        doc.add_text(self.id_field, &id_str);
        doc.add_text(self.content_field, &chunk.content);
        doc.add_text(self.file_path_field, &chunk.metadata.file_path);
        doc.add_text(self.tenant_id_field, &chunk.metadata.tenant_id);
        doc.add_text(self.user_id_field, &chunk.metadata.user_id);
        doc.add_text(
            self.timestamp_field,
            chrono::DateTime::from_timestamp(chunk.metadata.timestamp, 0)
                .map(|dt| dt.to_rfc3339())
                .unwrap_or_default(),
        );
        doc.add_text(
            self.expires_at_field,
            chrono::DateTime::from_timestamp(chunk.metadata.expires_at, 0)
                .map(|dt| dt.to_rfc3339())
                .unwrap_or_default(),
        );
        if let Some(session_id) = &chunk.metadata.session_id {
            doc.add_text(self.session_id_field, session_id);
        }
        if let Some(mt) = &chunk.metadata.memory_type {
            doc.add_text(self.memory_type_field, serde_json::ser::to_string(mt).unwrap());
        }

        writer.add_document(doc).map_err(|e| Error::Storage(e.to_string()))?;
        writer.commit().map_err(|e| Error::Storage(e.to_string()))?;
        Ok(())
    }

    async fn delete_chunk(&self, chunk_id: &ChunkId) -> Result<()> {
        let id_str = chunk_id.to_string();
        let mut writer = self.writer.write().await;
        let term = tantivy::Term::from_field_text(self.id_field, &id_str);
        writer.delete_term(term);
        writer.commit().map_err(|e| Error::Storage(e.to_string()))?;
        Ok(())
    }

    async fn get_chunk(&self, chunk_id: &ChunkId) -> Result<Option<Chunk>> {
        let searcher = self.reader.searcher();
        let id_str = chunk_id.to_string();
        let query_parser = QueryParser::for_index(&self.index, vec![self.id_field]);
        let query = query_parser
            .parse_query(&id_str)
            .map_err(|e| Error::Retrieval(e.to_string()))?;

        let results = searcher
            .search(&query, &TopDocs::with_limit(1).order_by_score())
            .map_err(|e| Error::Retrieval(e.to_string()))?;

        if let Some((_score, doc_address)) = results.first() {
            let doc: TantivyDocument = searcher.doc(*doc_address).map_err(|e| Error::Storage(e.to_string()))?;

            let get_text = |field: Field| -> Option<String> {
                doc.get_first(field).and_then(|v| v.as_str()).map(|s| s.to_string())
            };

            let id_from_doc: Option<String> = get_text(self.id_field);
            let content: Option<String> = get_text(self.content_field);
            let file_path: Option<String> = get_text(self.file_path_field);
            let tenant_id: Option<String> = get_text(self.tenant_id_field);
            let user_id: Option<String> = get_text(self.user_id_field);
            let timestamp_str: Option<String> = get_text(self.timestamp_field);
            let expires_at_str: Option<String> = get_text(self.expires_at_field);
            let session_id: Option<String> = get_text(self.session_id_field);
            let memory_type: Option<String> = get_text(self.memory_type_field);

            if let (Some(_), Some(content), Some(file_path), Some(tenant_id), Some(user_id), Some(ts), Some(exp)) =
                (id_from_doc, content, file_path, tenant_id, user_id, timestamp_str, expires_at_str)
            {
                let timestamp_dt = chrono::DateTime::parse_from_rfc3339(&ts)
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .ok();
                let expires_at_dt = chrono::DateTime::parse_from_rfc3339(&exp)
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .ok();

                if let (Some(timestamp_dt), Some(expires_at_dt)) = (timestamp_dt, expires_at_dt) {
                    let metadata = ragfs_core::ChunkMetadata {
                        tenant_id,
                        user_id,
                        file_path,
                        timestamp: timestamp_dt.timestamp(),
                        session_id,
                        expires_at: expires_at_dt.timestamp(),
                        memory_type: memory_type.and_then(|s| serde_json::from_str(&s).ok()),
                    };
                    return Ok(Some(Chunk::new(chunk_id.file_uuid, chunk_id.version, content, metadata)));
                }
            }
        }
        Ok(None)
    }

    async fn search_dense(
        &self,
        _query: &[f32],
        _filter: &SearchFilter,
        _limit: usize,
    ) -> Result<Vec<ragfs_core::SearchResult>> {
        Ok(vec![])
    }

    async fn search_bm25(
        &self,
        query: &str,
        filter: &SearchFilter,
        limit: usize,
    ) -> Result<Vec<Bm25Result>> {
        let searcher = self.reader.searcher();
        let query_parser = QueryParser::for_index(
            &self.index,
            vec![self.content_field, self.file_path_field],
        );

        let query_str = format!(
            "({query}) AND tenant_id:{tenant_id} AND user_id:{user_id}",
            tenant_id = filter.tenant_id,
            user_id = filter.user_id
        );

        let query = query_parser
            .parse_query(&query_str)
            .map_err(|e| Error::Retrieval(e.to_string()))?;

        let results = searcher
            .search(&query, &TopDocs::with_limit(limit).order_by_score())
            .map_err(|e| Error::Retrieval(e.to_string()))?;

        let mut bm25_results = Vec::new();
        for (score, doc_address) in results {
            let doc: TantivyDocument = searcher
                .doc(doc_address)
                .map_err(|e| Error::Storage(e.to_string()))?;

            let get_text = |field: Field| -> Option<String> {
                doc.get_first(field).and_then(|v| v.as_str()).map(|s| s.to_string())
            };

            if let (Some(chunk_id_str), Some(content), Some(file_path)) =
                (get_text(self.id_field), get_text(self.content_field), get_text(self.file_path_field))
            {
                bm25_results.push(Bm25Result {
                    chunk_id: chunk_id_str,
                    content,
                    file_path,
                    score,
                });
            }
        }

        Ok(bm25_results)
    }

    async fn upsert_chunk_metadata(&self, _metadata: &ragfs_core::ChunkMetadata) -> Result<()> {
        Ok(())
    }

    async fn reconcile_chunk(&self, chunk: &Chunk) -> Result<bool> {
        let existing = self.get_chunk(&chunk.id).await?;
        Ok(existing.map(|c| c.content == chunk.content).unwrap_or(false))
    }
}