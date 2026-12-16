//! Crowd counting + head localisation HTTP service.
//!
//! POST a multipart image and receive an annotated JPEG; the integer head count
//! is returned in the `X-Head-Count` response header. The model is the Awiros
//! PET checkpoint (`PET_Finetuned.safetensors`) running on pure-CPU candle.

mod imaging;
mod model;

use std::io::Cursor;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, HeaderValue};
use axum::http::{HeaderMap, HeaderName, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use candle_core::Device;
use image::codecs::jpeg::JpegEncoder;
use image::{ImageEncoder, RgbImage};
use serde::Serialize;

use model::pet::Pet;
use model::weights::Weights;

/// Bound upload buffering on small-memory devices.
const MAX_UPLOAD: usize = 16 * 1024 * 1024;

/// Default longest side fed to the network. This is the requested 1024 px cap;
/// use PET_MAX_SIDE=512 on devices with a smaller process-memory budget.
const DEFAULT_MAX_SIDE: usize = 1024;

/// JPEG quality for the annotated image returned by the API. This keeps the
/// response compact for clients on mobile data or an internet tunnel.
const JPEG_QUALITY: u8 = 88;

struct AppState {
    pet: Arc<Pet>,
    device: Device,
    /// Longest side actually fed to the network (`0` = use the 2560 px safety cap).
    max_side: usize,
    api_key: Arc<str>,
    /// Inference is CPU- and memory-heavy; never allow concurrent image runs
    /// to multiply peak RAM usage on mobile devices.
    inference_permit: Arc<tokio::sync::Semaphore>,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let weights = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("PET_MODEL_PATH").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("PET_Finetuned.safetensors"));
    let port: u16 = match std::env::args().nth(2) {
        Some(port) => port.parse().context("port argument must be a valid u16")?,
        None => std::env::var("PORT")
            .unwrap_or_else(|_| "8080".to_owned())
            .parse()
            .context("PORT must be a valid u16")?,
    };

    // Optional cap on the longest side: 3rd CLI arg, else `PET_MAX_SIDE`, else
    // the default. `0` bypasses the mobile cap but retains the 2560 px safety cap.
    let max_side: usize = std::env::args()
        .nth(3)
        .or_else(|| std::env::var("PET_MAX_SIDE").ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_SIDE);

    let api_key = std::env::var("PET_API_KEY")
        .context("set PET_API_KEY to a private token of at least 32 characters")?;
    anyhow::ensure!(api_key.len() >= 32, "PET_API_KEY must be at least 32 characters");

    let device = Device::Cpu;
    println!("loading weights from {}", weights.display());
    let w = Weights::load(&weights, &device)
        .with_context(|| format!("failed to load `{}`", weights.display()))?;
    let pet = Pet::load(&w)?;
    drop(w);
    println!("model ready (max side {} px)", max_side);

    let state = Arc::new(AppState {
        pet: Arc::new(pet),
        device,
        max_side,
        api_key: Arc::from(api_key),
        inference_permit: Arc::new(tokio::sync::Semaphore::new(1)),
    });

    let app = Router::new()
        .route("/healthz", get(|| async { StatusCode::NO_CONTENT }))
        .route("/api/count", post(count))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    println!("listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn count(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Response, (StatusCode, Json<ErrorResponse>)> {
    let expected = format!("Bearer {}", state.api_key.as_ref());
    let supplied = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if supplied != expected.as_str() {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "missing or invalid bearer token".to_owned(),
            }),
        ));
    }

    // Reject rather than queue concurrent uploads. Queued image bodies and
    // overlapping tensor activations are a common source of mobile OOM kills.
    let permit = state
        .inference_permit
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse {
                    error: "server is busy counting another image; retry shortly".to_owned(),
                }),
            )
        })?;

    // Pull the first `file`/`image` field out of the multipart body.
    let mut bytes: Option<Vec<u8>> = None;
    while let Some(field) = multipart.next_field().await.map_err(bad_request)? {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" || name == "image" {
            let data = field.bytes().await.map_err(bad_request)?;
            bytes = Some(data.to_vec());
            break;
        }
    }
    let Some(bytes) = bytes else {
        return Err(bad_request_msg("no `file` field in the upload"));
    };

    // The model is CPU-bound; keep it off the async runtime threads.
    let state2 = state.clone();
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        run(&state2, bytes)
    })
        .await
        .map_err(|e| internal(e.to_string()))?;

    let outcome = result.map_err(|e| internal(format!("{e:#}")))?;
    let count_header = HeaderValue::from_str(&outcome.count.to_string())
        .map_err(|e| internal(e.to_string()))?;
    let mut response = Response::new(axum::body::Body::from(outcome.jpg));
    *response.status_mut() = StatusCode::OK;
    let response_headers = response.headers_mut();
    response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
    response_headers.insert(HeaderName::from_static("x-head-count"), count_header);
    response_headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

/// Image body plus the exact integer returned through `X-Head-Count`.
struct Outcome {
    count: usize,
    jpg: Vec<u8>,
}

fn run(state: &AppState, bytes: Vec<u8>) -> Result<Outcome> {
    let started = std::time::Instant::now();
    let prep = imaging::prepare(&bytes, state.max_side, &state.device)?;
    drop(bytes);
    let raw = state.pet.infer(
        &prep.input,
        &prep.mask,
        prep.resized_h,
        prep.resized_w,
    )?;
    let points = imaging::map_points(&raw, &prep);
    let count = points.len();
    let scale = prep.scale;

    // Inference is finished. Release its inputs before rendering/encoding the
    // result, reducing the peak overlap between model tensors and image buffers.
    drop(raw);
    drop(prep.input);
    drop(prep.mask);
    let annotated: RgbImage = imaging::fit_within(
        imaging::annotate(&prep.preview, scale, &points),
        state.max_side,
    );
    drop(points);
    drop(prep.preview);

    // Return JPEG bytes directly: no base64 copy or JSON image serialization.
    let mut jpg = Vec::new();
    JpegEncoder::new_with_quality(&mut Cursor::new(&mut jpg), JPEG_QUALITY)
        .write_image(
            annotated.as_raw(),
            annotated.width(),
            annotated.height(),
            image::ExtendedColorType::Rgb8,
        )
        .context("failed to encode JPEG")?;

    eprintln!(
        "counted {} heads (preview {}x{}) in {:.1}s",
        count,
        annotated.width(),
        annotated.height(),
        started.elapsed().as_secs_f32(),
    );

    Ok(Outcome { count, jpg })
}

fn bad_request(e: impl std::fmt::Display) -> (StatusCode, Json<ErrorResponse>) {
    bad_request_msg(e.to_string())
}

fn bad_request_msg(msg: impl Into<String>) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorResponse { error: msg.into() }),
    )
}

fn internal(msg: impl Into<String>) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorResponse { error: msg.into() }),
    )
}
