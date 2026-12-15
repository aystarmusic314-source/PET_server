//! Verbatim port of `models/transformer/utils.py` window helpers.
//!
//! All tensors use the PyTorch layout `(B, C, H, W)`.

use anyhow::Result;
use candle_core::Tensor;

/// `window_partition(x, window_size_h, window_size_w)`.
///
/// Input `(B, C, H, W)` -> `(wh * ww, num_win * B, C)`.
pub fn window_partition(x: &Tensor, wh: usize, ww: usize) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let nh = h / wh;
    let nw = w / ww;
    let x = x.permute((0, 2, 3, 1))?.contiguous()?; // (B, H, W, C)
    let x = x.reshape((b, nh, wh, nw, ww, c))?;
    let x = x.permute((0, 1, 3, 2, 4, 5))?.contiguous()?; // (B, nh, nw, wh, ww, C)
    let x = x.reshape((b * nh * nw, wh, ww, c))?;
    let x = x.reshape((b * nh * nw, wh * ww, c))?;
    Ok(x.permute((1, 0, 2))?.contiguous()?)
}

/// `enc_win_partition_reverse(windows, window_size_h, window_size_w, H, W)`.
///
/// Input `(wh * ww, num_win * B, C)` -> `(B, C, H, W)`.
pub fn enc_win_partition_reverse(
    windows: &Tensor,
    wh: usize,
    ww: usize,
    h: usize,
    w: usize,
) -> Result<Tensor> {
    let s1 = windows.dim(1)?;
    let c = windows.dim(2)?;
    let num_win = (h / wh) * (w / ww);
    let b = s1 / num_win;
    let x = windows.permute((1, 0, 2))?.contiguous()?; // (num_win*B, wh*ww, C)
    let x = x.reshape((b, h / wh, w / ww, wh, ww, c))?;
    let x = x.permute((0, 1, 3, 2, 4, 5))?.contiguous()?;
    let x = x.reshape((b, h, w, c))?;
    Ok(x.permute((0, 3, 1, 2))?.contiguous()?)
}

/// `enc_win_partition(src, pos_embed, mask, enc_win_h, enc_win_w)`.
///
/// `mask` is `(B, H, W)`; the returned mask is `(num_win * B, wh * ww)`.
pub fn enc_win_partition(
    src: &Tensor,
    pos_embed: &Tensor,
    mask: &Tensor,
    wh: usize,
    ww: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let src_win = window_partition(src, wh, ww)?;
    let pos_win = window_partition(pos_embed, wh, ww)?;
    let m = mask.unsqueeze(1)?; // (B, 1, H, W)
    let m = window_partition(&m, wh, ww)?; // (wh*ww, num_win*B, 1)
    let m = m.squeeze(2)?; // (wh*ww, num_win*B)
    let m = m.permute((1, 0))?.contiguous()?; // (num_win*B, wh*ww)
    Ok((src_win, pos_win, m))
}
