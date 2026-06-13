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
use ragfs::ingest::watcher::{debounced_watcher, FsEvent};
use ragfs::ingest::IngestPipeline;
#[cfg(not(feature = "local-embedding"))]
use ragfs::llm::cache::EmbeddingCache;
#[cfg(not(feature = "local-embedding"))]
use ragfs::llm::{LlmConfig, NoopEmbedder};
use ragfs::retrieval::RetrievalEngine;
use ragfs::storage::{TantivyStorage, TurboVecStorage};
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

    #[cfg(feature = "local-embedding")]
    let embedder: Arc<dyn Embedder> = {
        info!("using local embedding model (all-MiniLM-L6-v2) via candle");
        let e = local::build_local_embedder(config.vector_dimension)
            .await
            .expect("failed to initialize local embedder; try BM25-only mode by disabling local-embedding feature");
        let actual_dim = e.dimension();
        info!("local embedder reports dimension={actual_dim}");
        Arc::new(e) as Arc<dyn Embedder>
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
        Arc::new(EmbeddingCache::new(
            Arc::new(batched),
            config.embedding_cache_size,
        ))
    };

    let vec_dim = embedder.dimension();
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
    let index_file = turbovec_path.join("index.tvim");
    let tantivy_path = turbovec_path.join("tantivy-index");
    let (turbovec, _tv_path) = if index_file.exists() {
        match TurboVecStorage::load(&index_file) {
            Ok(tv) => (Arc::new(tv.with_path(index_file.clone())), turbovec_path),
            Err(e) => {
                info!("recreating turbovec index: {e}");
                std::fs::remove_dir_all(&turbovec_path)?;
                std::fs::create_dir_all(&turbovec_path)?;
                let tv = TurboVecStorage::new(vec_dim, 4)?;
                (Arc::new(tv.with_path(index_file.clone())), turbovec_path)
            }
        }
    } else {
        std::fs::create_dir_all(&turbovec_path)?;
        let tv = TurboVecStorage::new(vec_dim, 4)?;
        (Arc::new(tv.with_path(index_file.clone())), turbovec_path)
    };

    let tantivy: Arc<TantivyStorage> = Arc::new(TantivyStorage::new(&tantivy_path)?);

    let pipeline = Arc::new(IngestPipeline::new(
        turbovec.clone(),
        tantivy.clone(),
        embedder.clone(),
        config.clone(),
    ));

    // Rehydrate turbovec's metadata side-table from tantivy (source of truth)
    // after both stores have been loaded/recreated. Without this, dense search
    // returns empty post-restart because apply_filter needs the chunks HashMap.
    match pipeline.rehydrate_dense_from_sparse(10_000).await {
        Ok(0) => info!("no chunks to rehydrate from tantivy (fresh start)"),
        Ok(n) => info!("rehydrated {n} chunks into turbovec metadata"),
        Err(e) => tracing::error!("rehydrate failed: {e}"),
    }

    let watched = config.watched_paths.clone();
    info!("backfilling {} watched path(s)", watched.len());
    if let Err(e) = pipeline.backfill(watched.clone()).await {
        tracing::error!("backfill failed: {e}");
    } else {
        info!("backfill complete");
    }

    if !watched.is_empty() {
        let (_watcher, mut event_rx) = debounced_watcher(watched, 500).map_err(|e| {
            ragfs_core::RagfsError::Storage(format!("failed to start file watcher: {e}"))
        })?;
        info!("file watcher started (debounce=500ms)");
        let ingest_pipeline = pipeline.clone();
        tokio::spawn(async move {
            while let Some(event) = event_rx.recv().await {
                let path = match &event {
                    FsEvent::Created(p) | FsEvent::Modified(p) => p.clone(),
                    FsEvent::Deleted(p) => {
                        let user_id = &ingest_pipeline.config.user_id;
                        if let Err(e) = ingest_pipeline
                            .delete_file_chunks(&p.to_string_lossy(), user_id)
                            .await
                        {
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
    pipeline.start_dense_flush_loop();

    let retrieval = RetrievalEngine::new(turbovec.clone(), tantivy.clone());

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
        info!(
            "MCP HTTP server configured on http://{}",
            config.mcp_listen_addr
        );
    }

    let app = router(app_state);

    if cli.daemon {
        use ragfs::cli::Cli;
        Cli::write_pid(std::process::id()).map_err(ragfs_core::RagfsError::Config)?;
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
    if let Err(e) = pipeline.sparse.compact().await {
        tracing::error!("failed to compact tantivy index: {e}");
    }

    info!("shutdown complete");
}
