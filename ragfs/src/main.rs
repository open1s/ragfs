#[cfg(feature = "mcp")]
use ragfs::mcp;

use clap::Parser;
use ragfs::api::{router, AppState, Metrics, RateLimiter};
use ragfs::cli::Cli;
use ragfs::config::Config;
#[cfg(feature = "local-embedding")]
use ragfs::embedder::local;
#[cfg(not(feature = "local-embedding"))]
use ragfs::embedder::ApiEmbedder;
use ragfs::ingest::IngestPipeline;
#[cfg(not(feature = "local-embedding"))]
use ragfs::llm::cache::EmbeddingCache;
#[cfg(not(feature = "local-embedding"))]
use ragfs::llm::{LlmConfig, NoopEmbedder};
use ragfs::ingest::watcher::{debounced_watcher, FsEvent};
use ragfs::retrieval::RetrievalEngine;
use ragfs::storage::TurboVecStorage;
use ragfs::Result;
use ragfs_core::Embedder;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::signal;
use tracing::info;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(cmd) = &cli.command {
        tracing_subscriber::fmt::init();
        if let Err(e) = cli.run(cmd).await {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    // No subcommand and not --daemon: show help
    if !cli.daemon {
        let mut app: clap::Command = clap::Command::new("ragfs");
        app = app.about("Memory RAG sidecar — CLI + daemon");
        app.print_help().ok();
        println!();
        println!();
        println!("  Start the daemon:  ragfs start");
        println!("  Get help:          ragfs help");
        return Ok(());
    }

    tracing_subscriber::fmt::init();

    let config = Arc::new(Config::load()?);
    info!("ragfs starting (tenant={})", config.tenant_id);


    let turbovec_path = config
        .turbovec_index_path
        .clone()
        .map(|p| {
            let p_str = p.to_string_lossy();
            if p_str.ends_with('/') {
                p
            } else {
                PathBuf::from(format!("{}/", p_str))
            }
        })
        .unwrap_or_else(|| PathBuf::from(".ragfs/turbovec-index/"));
    let turbovec: Arc<TurboVecStorage> = if turbovec_path.exists() {
        Arc::new(TurboVecStorage::load(&turbovec_path)?)
    } else if config.turbovec_index_path.is_some() {
        let tv = TurboVecStorage::new(config.vector_dimension, 4)?;
        Arc::new(tv.with_path(turbovec_path))
    } else {
        Arc::new(TurboVecStorage::new(config.vector_dimension, 4)?)
    };

    #[cfg(feature = "local-embedding")]
    let embedder: Arc<dyn Embedder> = {
        let dim = config.vector_dimension;
        info!("using local embedding model (all-MiniLM-L6-v2) via candle");
        Arc::new(
            local::build_local_embedder(dim)
                .await
                .expect("failed to initialize local embedder; try BM25-only mode by disabling local-embedding feature"),
        ) as Arc<dyn Embedder>
    };
    #[cfg(not(feature = "local-embedding"))]
    let embedder: Arc<dyn Embedder> = if config.llm_api_key.is_empty() {
        info!("no LLM API key configured — running BM25-only mode (no dense search)");
        info!("to enable dense search, set llm_api_key or build with --features local-embedding");
        Arc::new(NoopEmbedder)
    } else {
        let api = ApiEmbedder::new(LlmConfig::from((*config).clone()));
        let batched = ragfs::embedder::BatchEmbedder::new(
            api,
            config.embed_batch_size,
            std::time::Duration::from_millis(config.embed_batch_timeout_ms),
        );
        Arc::new(EmbeddingCache::new(Arc::new(batched), config.embedding_cache_size))
    };

    let pipeline = Arc::new(IngestPipeline::new(
        turbovec.clone(),
        embedder.clone(),
        config.clone(),
    ));

    // Backfill: ingest existing files from watched paths
    let watched = config.watched_paths.clone();
    info!("backfilling {} watched path(s)", watched.len());
    if let Err(e) = pipeline.backfill(watched.clone()).await {
        tracing::error!("backfill failed: {e}");
    } else {
        info!("backfill complete");
    }

    // Start live file watcher
    if !watched.is_empty() {
        let (_watcher, mut event_rx) = debounced_watcher(watched, 500)
            .map_err(|e| ragfs_core::RagfsError::Storage(format!("failed to start file watcher: {e}")))?;
        info!("file watcher started (debounce=500ms)");
        let ingest_pipeline = pipeline.clone();
        tokio::spawn(async move {
            while let Some(event) = event_rx.recv().await {
                let path = match &event {
                    FsEvent::Created(p) | FsEvent::Modified(p) => p.clone(),
                    FsEvent::Deleted(p) => {
                        let user_id = &ingest_pipeline.config.user_id;
                        if let Err(e) = ingest_pipeline.delete_file_chunks(&p.to_string_lossy(), user_id).await {
                            tracing::error!("failed to delete chunks for {:?}: {e}", p);
                        }
                        continue;
                    }
                };
                info!("file event: {event:?} — ingesting {:?}", path);
                let user_id = &ingest_pipeline.config.user_id;
                if let Err(e) = ingest_pipeline.ingest_file(&path, user_id).await {
                    tracing::error!("failed to ingest {:?}: {e}", path);
                }
            }
        });
    } else {
        info!("no watched paths — running without file watcher");
    }

    pipeline.start_reconciliation_loop();

    let retrieval = RetrievalEngine::new(turbovec.clone());

    let rate_limiter = Arc::new(RateLimiter::new(
        config.rate_limit_max_requests,
        config.rate_limit_window_secs,
    ));
    let metrics = Arc::new(Metrics::new());

    let app_state = AppState {
        config: config.clone(),
        retrieval,
        embedder,
        pipeline: pipeline.clone(),
        rate_limiter,
        metrics,
        api_key: config.api_key.clone(),
    };

    #[cfg(feature = "mcp")]
    {
        let mcp_state = Arc::new(app_state.clone());
        let mcp_addr = config.mcp_listen_addr.clone();
        tokio::spawn(async move {
            if let Err(e) = mcp::run_mcp_http(mcp_state, &mcp_addr).await {
                tracing::error!("MCP server failed: {e}");
            }
        });
        info!("MCP HTTP server configured on http://{}", config.mcp_listen_addr);
    }

    let app = router(app_state);

    // Write PID file when running as daemon child
    if cli.daemon {
        use ragfs::cli::Cli;
        Cli::write_pid(std::process::id())
            .map_err(|e| ragfs_core::RagfsError::Config(e))?;
        info!("daemon PID {} written", std::process::id());
    }

    let addr = &config.api_listen_addr;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let local = listener.local_addr()?;
    println!("ragfs listening on http://{local}");
    info!("ragfs listening on http://{local}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(pipeline))
        .await?;

    info!("shutting down");
    Ok(())
}

async fn shutdown_signal(pipeline: Arc<IngestPipeline>) {
    let ctrl_c = signal::ctrl_c();
    let terminate = async {
        let mut stream = signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler");
        stream.recv().await
    };

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("shutdown signal received, flushing pending writes…");

    if let Err(e) = pipeline.run_reconciliation().await {
        tracing::error!("reconciliation during shutdown failed: {e}");
    }

    if let Err(e) = pipeline.dense.flush() {
        tracing::error!("failed to save turbovec index: {e}");
    }

    info!("shutdown complete");
}
