//! Crowd counting + head localisation HTTP service.
//!
//! Upload an image and get back the annotated image (head points + count)
//! together with the raw numbers. The model is the Awiros PET checkpoint
//! (`PET_Finetuned.safetensors`) running on pure-CPU candle, which makes the
//! binary portable to arm64 mobile hardware.

mod imaging;
mod model;

use std::io::Cursor;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use candle_core::Device;
use image::codecs::jpeg::JpegEncoder;
use image::{ImageEncoder, RgbImage};
use serde::Serialize;

use model::pet::Pet;
use model::weights::Weights;

/// The upload form served at `/`.
const INDEX_HTML: &str = include_str!("../static/index.html");

/// Largest upload we accept (the reference caps the longest side at 2560).
const MAX_UPLOAD: usize = 32 * 1024 * 1024;

/// Default longest side fed to the network. Larger uploads are downscaled so
/// inference time and peak memory stay bounded regardless of the input size.
/// `0` disables the cap (matching the reference `--upper_bound -1`).
const DEFAULT_MAX_SIDE: usize = 1024;

/// JPEG quality for the annotated image returned to the browser. A photo PNG is
/// many times larger than the equivalent JPEG, which makes the response slow to
/// transfer (and a common cause of `Failed to fetch` on flaky/mobile links).
const JPEG_QUALITY: u8 = 88;

struct AppState {
    pet: Arc<Pet>,
    device: Device,
    /// Longest side actually fed to the network (`0` = unlimited).
    max_side: usize,
}

#[derive(Serialize)]
struct CountResponse {
    count: usize,
    /// `[x, y]` head points in original-image pixels.
    points: Vec<[f32; 2]>,
    /// `data:image/jpeg;base64,...` of the annotated image.
    image: String,
    width: u32,
    height: u32,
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
        .unwrap_or_else(|| PathBuf::from("PET_Finetuned.safetensors"));
    let port: u16 = std::env::args()
        .nth(2)
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);

    // Optional cap on the longest side: 3rd CLI arg, else `PET_MAX_SIDE`, else
    // the default. `0` disables it. Lower it on slow/phone hardware.
    let max_side: usize = std::env::args()
        .nth(3)
        .or_else(|| std::env::var("PET_MAX_SIDE").ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_SIDE);

    let device = Device::Cpu;
    println!("loading weights from {}", weights.display());
    let w = Weights::load(&weights, &device)
        .with_context(|| format!("failed to load `{}`", weights.display()))?;
    let pet = Pet::load(&w)?;
    println!("model ready (max side {} px)", max_side);

    let state = Arc::new(AppState {
        pet: Arc::new(pet),
        device,
        max_side,
    });

    let app = Router::new()
        .route("/", get(index))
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

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn count(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<impl IntoResponse, (StatusCode, Json<ErrorResponse>)> {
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
    let result = tokio::task::spawn_blocking(move || run(&state2, &bytes))
        .await
        .map_err(|e| internal(e.to_string()))?;

    match result {
        Ok(resp) => Ok((StatusCode::OK, Json(resp.into_json()))),
        Err(e) => Err(internal(format!("{e:#}"))),
    }
}

/// The successful response plus the raw image bytes, converted to JSON on the
/// way out.
struct Outcome {
    count: usize,
    points: Vec<[f32; 2]>,
    jpg: Vec<u8>,
    width: u32,
    height: u32,
}

impl Outcome {
    fn into_json(self) -> CountResponse {
        CountResponse {
            count: self.count,
            points: self.points,
            image: format!(
                "data:image/jpeg;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&self.jpg)
            ),
            width: self.width,
            height: self.height,
        }
    }
}

fn run(state: &AppState, bytes: &[u8]) -> Result<Outcome> {
    let started = std::time::Instant::now();
    let prep = imaging::prepare(bytes, state.max_side, &state.device)?;
    let raw = state.pet.infer(
        &prep.input,
        &prep.mask,
        prep.resized_h,
        prep.resized_w,
    )?;
    let points = imaging::map_points(&raw, &prep);
    // Cap the preview size as well: the annotation is drawn at the original
    // resolution, so without this a large upload returns a many-megabyte image.
    let annotated: RgbImage = imaging::fit_within(imaging::annotate(&prep, &points), state.max_side);

    // Encode as JPEG: a full-resolution photo PNG is many megabytes (slow to
    // send, a frequent `Failed to fetch` trigger); JPEG is a fraction of that.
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
        points.len(),
        annotated.width(),
        annotated.height(),
        started.elapsed().as_secs_f32(),
    );

    Ok(Outcome {
        count: points.len(),
        points,
        jpg,
        width: prep.orig_w(),
        height: prep.orig_h(),
    })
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
