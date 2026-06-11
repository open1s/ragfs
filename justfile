default: check

# Run all tests
test:
    cargo test -- --test-threads=1

# Run clippy with deny warnings
lint:
    cargo clippy -- -D warnings

# Check formatting
fmt:
    cargo fmt -- --check

# Fix formatting
fmt-fix:
    cargo fmt

# Build (debug)
build:
    cargo build

# Build (release)
build-release:
    cargo build --release

# Run the daemon
run:
    cargo run

# Run with full logging
run-verbose:
    RUST_LOG=debug cargo run

# All checks (fmt + lint + test)
check: fmt lint test

# Clean build artifacts
clean:
    cargo clean

# Watch tests (requires cargo-watch)
watch:
    cargo watch -x 'test -- --test-threads=1'

# Check for outdated dependencies
outdated:
    cargo outdated

# Generate docs
doc:
    cargo doc --no-deps

# Count lines of code
cloc:
    @echo "--- Rust source ---"
    @find . -name "*.rs" -not -path "./target/*" -not -path "./*/target/*" | xargs wc -l | tail -1

# Build Docker image
docker-build:
    docker compose build

# Run with Docker Compose
docker-up:
    docker compose up -d

# Stop Docker Compose
docker-down:
    docker compose down

# --- Release ---

# Dry-run a version bump (requires cargo-release)
release-dry-run *version="patch":
    cargo release --workspace {{version}} --execute=false

# Bump version, tag, and push (requires cargo-release)
release *version="patch":
    cargo release --workspace {{version}}

# Publish both crates to crates.io
publish:
    cargo publish -p ragfs-core && cargo publish -p ragfs
