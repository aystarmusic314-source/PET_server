# PET crowd counter API (Termux / CPU)

This server exposes a single authenticated REST endpoint. It has no browser UI. Send a multipart image and receive the annotated JPEG as the response body; the head count is included both in the image title and as an integer in the `X-Head-Count` response header.

The repository's `PET_Finetuned.safetensors` is a placeholder, not a usable checkpoint. Put the real PET checkpoint on the phone and do not commit it.

## Termux startup

Build from Termux's private home directory (not shared storage), so Cargo's build output is usable and persistent:

```sh
pkg update
pkg install rust clang make
cd ~/pet

unset RUSTFLAGS
export RUSTFLAGS="-C link-arg=-Wl,--threads=1"
export CARGO_BUILD_JOBS=1
cargo build --release

# Choose a private, long random token and keep it for both server and clients.
export PET_API_KEY="replace-with-a-private-token-at-least-32-characters-long"
PET_MAX_SIDE=1024 ./target/release/crowd-count-pet ./PET_Finetuned.safetensors 8080
```

The default inference cap is **1024 px**. PET pads inputs to 256-pixel blocks. `PET_MAX_SIDE=768` or `512` lowers memory use at the cost of small-head detail; use a lower value if Android kills the process. Only one inference is admitted at once; simultaneous requests get HTTP 503. Uploads are limited to 16 MiB and images above 24 megapixels are rejected before full decoding.

### Important: the 512 MiB target

This code releases large backbone intermediates as soon as they are no longer needed, drops request tensors before encoding the output, and avoids base64/JSON copies by returning the JPEG directly. However, **512 MiB at 1024 px cannot be guaranteed with this model and the current F32 Candle CPU implementation**. A 225 MB checkpoint alone occupies a substantial part of that budget, and VGG/PET needs large full-precision feature maps and temporary convolution buffers. Android also needs memory outside this process. Profile on the actual phone; if it OOMs, reduce `PET_MAX_SIDE` (start at 768, then 512). A reliable 1024 px / 512 MiB guarantee would require a separately validated quantized or memory-optimized inference runtime/model, not just HTTP or Rust-side cache changes.

## API

`POST /api/count` expects `multipart/form-data` with a field named `image` or `file`, and requires the bearer token configured in `PET_API_KEY`:

```sh
curl -sS -D response.headers \
  -H "Authorization: Bearer $PET_API_KEY" \
  -F "image=@crowd.jpg" \
  https://YOUR_HTTPS_TUNNEL_HOST/api/count \
  -o annotated.jpg

grep -i '^x-head-count:' response.headers
```

Success response:

- Body: annotated `image/jpeg`
- `X-Head-Count`: base-10 integer count
- `Cache-Control: no-store`

Errors are JSON with an appropriate HTTP error status. The server has no frontend route. For trusted LAN-only testing, replace the URL with `http://PHONE_LAN_IP:8080/api/count`.

## Access from outside your Wi-Fi

The server binds to `0.0.0.0`, but that only makes it reachable on interfaces the phone/network can route to; it does **not** create internet reachability. For access from anywhere, put an HTTPS reverse proxy/tunnel in front of port 8080 (for example, an outbound tunnel service) or use a VPN overlay for private access. Many mobile providers and home ISPs use CGNAT, where router port-forwarding cannot work. If using a public IP and port forwarding, reserve the phone's LAN address and forward the port deliberately.

Do not expose this plain-HTTP port directly to the public internet: the bearer token and uploaded images need TLS in transit. Keep the API token private, use HTTPS at the proxy/tunnel, and restrict who can reach it. The token protects inference from anonymous use, which otherwise could consume the phone's CPU/RAM and data.

## Build notes

`CARGO_BUILD_JOBS=1` limits concurrent compilation; it does not eliminate transitive crates used by Candle, Axum, image decoding, and this server. Unused Axum defaults, Tokio's `full` feature, and the browser/base64 response path are removed. The first clean build can still compile many crates; subsequent builds reuse `target/`. Do not run `cargo clean` between builds.

The safetensors names must match the PET model configuration documented in `src/model/pet.rs`. A checkpoint for another model/configuration will not work.
