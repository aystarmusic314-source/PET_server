FROM rust:1-bookworm AS builder

WORKDIR /app
ENV CARGO_BUILD_JOBS=1

COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/crowd-count-pet /usr/local/bin/crowd-count-pet
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENV PET_MODEL_PATH=/var/data/PET_Finetuned.safetensors
EXPOSE 8080
ENTRYPOINT ["sh", "/usr/local/bin/docker-entrypoint.sh"]
