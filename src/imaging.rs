//! Image decoding, PET preprocessing (resize, normalize, pad-to-256) and the
//! annotated-output rendering.
//!
//! The preprocessing mirrors the HuggingFace release `test.py`:
//! `cv2.cvtColor(BGR->RGB)` -> optional resize -> `ToTensor()` +
//! `Normalize(mean, std)` -> pad to multiples of 256 with a matching boolean
//! mask (see `_max_by_axis_pad` in `util/misc.py`).

use std::io::Cursor;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use image::{imageops::FilterType, Rgb, RgbImage};

/// ImageNet normalization statistics used by the reference `PET_TRANSFORM`.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Images are padded to multiples of this block size (see `_max_by_axis_pad`).
const PAD_BLOCK: usize = 256;

/// Hard cap on the longest side when no explicit bound is given.
const DEFAULT_MAX_SIDE: usize = 2560;
/// Reject decompression bombs before allocating a full RGB image. 24 MP bounds
/// the decoded RGB buffer to about 72 MiB, even on low-memory phones.
const MAX_IMAGE_PIXELS: u64 = 24_000_000;

/// Everything needed to run inference and map the result back.
pub struct Prepared {
    /// `(1, 3, H, W)` normalized, zero-padded input.
    pub input: Tensor,
    /// `(1, H, W)` `u8` padding mask (`1` = padded).
    pub mask: Tensor,
    /// Bounded-resolution RGB image used for the returned preview.
    pub preview: RgbImage,
    /// Original dimensions before resize.
    pub original_w: u32,
    pub original_h: u32,
    pub resized_w: usize,
    pub resized_h: usize,
    /// Resize factor applied to the original image.
    pub scale: f64,
}

impl Prepared {
    pub fn orig_w(&self) -> u32 {
        self.original_w
    }

    pub fn orig_h(&self) -> u32 {
        self.original_h
    }
}

/// Decode `bytes` and build the padded/normalized network input.
///
/// `max_side` caps the longest side; `0` uses the hard 2560 px safety cap.
pub fn prepare(bytes: &[u8], max_side: usize, dev: &Device) -> Result<Prepared> {
    let (ow, oh) = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to identify image format")?
        .into_dimensions()
        .context("failed to read image dimensions")?;
    anyhow::ensure!(ow > 0 && oh > 0, "image has zero size");
    anyhow::ensure!(
        ow as u64 * oh as u64 <= MAX_IMAGE_PIXELS,
        "image is too large to decode safely (maximum 24 megapixels)"
    );
    // Consume the decoder so we do not keep its full-resolution buffer alive
    // alongside the RGB allocation longer than necessary.
    let rgb = image::load_from_memory(bytes)
        .context("failed to decode image")?
        .into_rgb8();

    let max_dim = ow.max(oh) as f64;
    let scale = if max_side != 0 && max_dim > max_side as f64 {
        max_side as f64 / max_dim
    } else if max_dim > DEFAULT_MAX_SIDE as f64 {
        DEFAULT_MAX_SIDE as f64 / max_dim
    } else {
        1.0
    };

    let (rw, rh, resized) = if scale == 1.0 {
        (ow as usize, oh as usize, rgb)
    } else {
        let nw = ((ow as f64 * scale).round() as usize).max(1);
        let nh = ((oh as f64 * scale).round() as usize).max(1);
        let resized = image::imageops::resize(&rgb, nw as u32, nh as u32, FilterType::Triangle);
        // Drop the full-resolution photo before creating inference tensors.
        drop(rgb);
        (nw, nh, resized)
    };

    // Pad both axes to the next multiple of `PAD_BLOCK`.
    let ph = rh.div_ceil(PAD_BLOCK) * PAD_BLOCK;
    let pw = rw.div_ceil(PAD_BLOCK) * PAD_BLOCK;

    let plane = ph * pw;
    let mut data = vec![0f32; 3 * plane];
    for y in 0..rh {
        for x in 0..rw {
            let px = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                let v = px[c] as f32 / 255.0;
                data[c * plane + y * pw + x] = (v - MEAN[c]) / STD[c];
            }
        }
    }
    let input = Tensor::from_vec(data, (1usize, 3usize, ph, pw), dev)?;

    let mut mdata = vec![1u8; plane];
    for y in 0..rh {
        for x in 0..rw {
            mdata[y * pw + x] = 0;
        }
    }
    let mask = Tensor::from_vec(mdata, (1usize, ph, pw), dev)?;

    Ok(Prepared {
        input,
        mask,
        preview: resized,
        original_w: ow,
        original_h: oh,
        resized_w: rw,
        resized_h: rh,
        scale,
    })
}

/// Map points from padded-image pixels back to the original image pixels,
/// reproducing the clipping/rescaling of `infer_pet_points`.
pub fn map_points(points: &[[f32; 2]], p: &Prepared) -> Vec<[f32; 2]> {
    let (ow, oh) = (p.orig_w(), p.orig_h());
    let mut out = Vec::with_capacity(points.len());
    for [x, y] in points {
        let mut x = x.clamp(0.0, (p.resized_w - 1) as f32);
        let mut y = y.clamp(0.0, (p.resized_h - 1) as f32);
        if p.scale != 1.0 {
            x /= p.scale as f32;
            y /= p.scale as f32;
        }
        out.push([
            x.clamp(0.0, (ow - 1) as f32),
            y.clamp(0.0, (oh - 1) as f32),
        ]);
    }
    out
}

/// Render the green head points plus a `Count : N` title bar.
pub fn annotate(img: &RgbImage, resize_scale: f64, points: &[[f32; 2]]) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let max_dim = w.max(h) as f32;
    let radius = ((max_dim * 0.004).round() as i32).max(3);

    let scale = ((max_dim / 200.0).round() as usize).clamp(2, 10);
    let text = format!("Count : {}", points.len());
    let (_, th) = text_size(&text, scale);
    let margin = (th / 2).max(6);
    let bar_h = (th + 2 * margin) as u32;

    let mut out = RgbImage::new(w, h + bar_h);
    // White title bar.
    for y in 0..bar_h {
        for x in 0..w {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        }
    }
    // Copy the image below the bar.
    for y in 0..h {
        for x in 0..w {
            out.put_pixel(x, y + bar_h, *img.get_pixel(x, y));
        }
    }
    draw_text(&mut out, margin as i32, margin as i32, &text, scale, Rgb([0, 0, 0]));

    let green = Rgb([0, 255, 0]);
    for [x, y] in points {
        // Points are in original-image coordinates; scale them onto the
        // bounded-resolution image used for the preview.
        draw_disc(
            &mut out,
            *x * resize_scale as f32,
            *y * resize_scale as f32 + bar_h as f32,
            radius,
            green,
        );
    }
    out
}

/// Downscale `img` so its longest side is at most `max_side` (no-op otherwise).
///
/// The image is already bounded by preprocessing; this final guard also
/// includes the count-title bar in the maximum preview dimensions.
pub fn fit_within(img: RgbImage, max_side: usize) -> RgbImage {
    let (w, h) = img.dimensions();
    let max_dim = w.max(h) as usize;
    if max_side == 0 || max_dim <= max_side {
        return img;
    }
    let s = max_side as f64 / max_dim as f64;
    let nw = ((w as f64 * s).round() as u32).max(1);
    let nh = ((h as f64 * s).round() as u32).max(1);
    image::imageops::resize(&img, nw, nh, FilterType::Triangle)
}

fn draw_disc(img: &mut RgbImage, cx: f32, cy: f32, radius: i32, color: Rgb<u8>) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let x = cx.round() as i32 + dx;
            let y = cy.round() as i32 + dy;
            if x >= 0 && y >= 0 && x < w && y < h {
                img.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}

fn text_size(text: &str, scale: usize) -> (usize, usize) {
    let n = text.chars().count();
    let w = if n == 0 { 0 } else { n * 6 * scale - scale };
    (w, 7 * scale)
}

/// Draw `text` with the built-in 5x7 bitmap font, at `(x, y)` top-left.
fn draw_text(img: &mut RgbImage, x: i32, y: i32, text: &str, scale: usize, color: Rgb<u8>) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let mut cursor = x;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (ry, row) in rows.iter().enumerate() {
            for rx in 0..5 {
                if row & (1 << (4 - rx)) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    for sx in 0..scale {
                        let px = cursor + (rx * scale + sx) as i32;
                        let py = y + (ry * scale + sy) as i32;
                        if px >= 0 && py >= 0 && px < w && py < h {
                            img.put_pixel(px as u32, py as u32, color);
                        }
                    }
                }
            }
        }
        cursor += (6 * scale) as i32;
    }
}

/// Minimal 5x7 bitmap font: digits, `Count :`, space, dot and dash.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'o' => [0b00000, 0b00000, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110],
        'u' => [0b00000, 0b00000, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101],
        'n' => [0b00000, 0b00000, 0b11110, 0b10001, 0b10001, 0b10001, 0b10001],
        't' => [0b01000, 0b01000, 0b11110, 0b01000, 0b01000, 0b01001, 0b00110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}
