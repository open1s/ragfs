use ragfs::api::{router, AppState};
use ragfs::config::Config;
use ragfs::embedder::ApiEmbedder;
use ragfs::ingest::IngestPipeline;
use ragfs::llm::LlmConfig;
use ragfs::retrieval::RetrievalEngine;
use ragfs::storage::{TantivyStorage, TurboVecStorage};
use ragfs::Result;
use std::sync::Arc;
use tracing::info;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let config = Config::load()?;
    info!("ragfs starting (tenant={})", config.tenant_id);

    let turbovec = Arc::new(TurboVecStorage::new(config.vector_dimension, 4)?);

    let tantivy = Arc::new(TantivyStorage::new(&config.tantivy_index_path)?);

    let embedder = Arc::new(ApiEmbedder::new(LlmConfig::from(config.clone())));

    let pipeline = Arc::new(IngestPipeline::new(
        turbovec.clone(),
        tantivy.clone(),
        embedder.clone(),
        Arc::new(config.clone()),
    ));
    pipeline.start_reconciliation_loop();

    let retrieval = RetrievalEngine::new(turbovec.clone(), tantivy.clone());

    let app = router(AppState {
        retrieval,
        embedder,
        pipeline,
    });

    let addr = &config.api_listen_addr;
    info!("ragfs listening on {addr}");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    info!("shutting down");
    Ok(())
}

async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("failed to install ctrl+c handler");
}
