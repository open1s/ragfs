FROM rust:1.86-slim-bookworm AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY ragfs-core ragfs-core/
COPY ragfs ragfs/

RUN cargo build --release && cp target/release/ragfs /usr/local/bin/ragfs

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/ragfs /usr/local/bin/ragfs

EXPOSE 9876

ENTRYPOINT ["ragfs"]