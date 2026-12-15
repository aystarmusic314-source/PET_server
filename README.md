# PET crowd-counting server (CPU / Termux)

This is a single-image HTTP service: upload an image to `/` or `POST /api/count` and get the head count, point coordinates, and an annotated JPEG. The model is kept in a local `PET_Finetuned.safetensors` file; the small checkpoint tracked in this repository is only a placeholder and is **not** usable model data.

## 2 GB Android / Termux

Put the real checkpoint on the phone (do not commit it), then build from Termux's private home directory, not from shared storage:

```sh
pkg update
pkg install rust clang make
cd ~/pet
# Copy the actual checkpoint here, if it is not already present.
# cp ~/storage/shared/PET_Finetuned.safetensors ./PET_Finetuned.safetensors

unset RUSTFLAGS
export RUSTFLAGS="-C link-arg=-Wl,--threads=1"
export CARGO_BUILD_JOBS=1
cargo build --release
./target/release/crowd-count-pet ./PET_Finetuned.safetensors 8080
```

Open `http://PHONE_LAN_IP:8080` from another device on the same Wi-Fi. Allow Termux through Android's battery/background restrictions if Android suspends the server.

The default maximum inference side is **768 px**, padded internally to 256-pixel blocks. This is intentionally lower than the previous 1024 px default to reduce PET's large intermediate feature/attention tensors and runtime on a 2 GB phone. It can reduce accuracy for very small heads. To favor detail over memory, try `PET_MAX_SIDE=1024` (or pass `1024` as the third argument); use lower values such as `512` if the phone still gets killed. Avoid `0` on a memory-constrained device: it bypasses the 768 px mobile cap (while retaining a 2560 px hard safety cap). At most one inference runs at a time; a simultaneous request receives HTTP 503 rather than risking overlapping inference OOMs. Uploads are limited to 16 MiB and images above 24 megapixels are rejected before full decoding.

For predictable repeat use, reuse the same release build. `CARGO_BUILD_JOBS=1` limits concurrent compilation, but it does not reduce the number of crates needed: Cargo compiles the transitive crates required by Candle, Axum, image decoding, and this application. Axum's unused default feature bundle and Tokio's `full` feature have been removed. The first clean build can still compile hundreds of dependency crates and take a while; subsequent builds reuse `target/` and compile only changed dependencies. Do not run `cargo clean` between builds.

The service bounds preview image memory by annotating the already-downscaled RGB image instead of making a second full-resolution copy. It also drops the source-resolution image after resizing, limits decoded pixel count, and rejects overlapping inferences. The browser revokes old preview URLs and clears previous result images when selecting or clearing files. The inference model itself remains resident between requests, which is required for a usable server; per-image input and intermediate tensors are owned by each inference and released when it finishes.

## Model weights

Replace the placeholder `PET_Finetuned.safetensors` with the correct checkpoint on the phone. Keep real weights out of Git (they are large and usually exceed GitHub's file-size limit). This server expects the PET safetensors parameter names documented in `src/model/pet.rs`; a checkpoint from a different model/configuration will fail to load or produce invalid results.

## API

`POST /api/count` accepts multipart form data with a `file` or `image` field. The successful JSON response contains:

- `count`: detected head count
- `points`: head points in original-image pixel coordinates
- `image`: annotated JPEG as a data URL
- `width`, `height`: original image dimensions
