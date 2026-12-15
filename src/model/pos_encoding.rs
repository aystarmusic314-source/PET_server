//! `PositionEmbeddingSine` from `models/position_encoding.py`
//! (`num_pos_feats = hidden_dim / 2 = 128`, `normalize = True`, `scale = 2*pi`).

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

pub struct PositionEmbeddingSine {
    pub num_pos_feats: usize,
    pub temperature: f64,
    pub scale: f64,
}

impl PositionEmbeddingSine {
    pub fn new() -> Self {
        Self {
            num_pos_feats: 128,
            temperature: 10000.0,
            scale: 2.0 * std::f64::consts::PI,
        }
    }

    /// `mask` is `(B, H, W)` `u8` with `1` marking padded pixels.
    /// Returns `(B, 2 * num_pos_feats, H, W)`.
    pub fn forward(&self, mask: &Tensor, dev: &Device) -> Result<Tensor> {
        let (b, h, w) = mask.dims3()?;
        let not_mask = mask.to_dtype(DType::F32)?.affine(-1.0, 1.0)?; // 1 - mask

        let y_embed = not_mask.cumsum(1)?;
        let x_embed = not_mask.cumsum(2)?;
        let eps = 1e-6f32;

        let y_last = y_embed
            .narrow(1, h - 1, 1)?
            .broadcast_add(&Tensor::new(eps, dev)?)?; // (B, 1, W)
        let x_last = x_embed
            .narrow(2, w - 1, 1)?
            .broadcast_add(&Tensor::new(eps, dev)?)?; // (B, H, 1)
        let scale = Tensor::new(self.scale as f32, dev)?;
        let y_embed = y_embed.broadcast_div(&y_last)?.broadcast_mul(&scale)?;
        let x_embed = x_embed.broadcast_div(&x_last)?.broadcast_mul(&scale)?;

        // dim_t[i] = temperature ^ (2 * (i // 2) / num_pos_feats)
        let dim_t = self.dim_t(dev)?;

        let pos_x = self.encode(&x_embed, &dim_t, b, h, w)?;
        let pos_y = self.encode(&y_embed, &dim_t, b, h, w)?;

        let pos = Tensor::cat(&[&pos_y, &pos_x], 3)?; // (B, H, W, 2 * feats)
        Ok(pos.permute((0, 3, 1, 2))?.contiguous()?)
    }

    fn dim_t(&self, dev: &Device) -> Result<Tensor> {
        let half = self.num_pos_feats / 2;
        let mut dim_t = Vec::with_capacity(self.num_pos_feats);
        for k in 0..half {
            let v = self.temperature.powf((2.0 * k as f64) / self.num_pos_feats as f64) as f32;
            dim_t.push(v);
            dim_t.push(v);
        }
        Ok(Tensor::from_vec(dim_t, (self.num_pos_feats,), dev)?)
    }

    fn encode(
        &self,
        embed: &Tensor,
        dim_t: &Tensor,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Tensor> {
        let half = self.num_pos_feats / 2;
        let e = embed
            .unsqueeze(3)? // (B, H, W, 1)
            .broadcast_div(dim_t)?; // (B, H, W, num_pos_feats)
        let e = e.reshape((b, h, w, half, 2))?;
        let even = e.narrow(4, 0, 1)?.squeeze(4)?.sin()?; // (B, H, W, half)
        let odd = e.narrow(4, 1, 1)?.squeeze(4)?.cos()?;
        let stacked = Tensor::stack(&[even, odd], 4)?; // (B, H, W, half, 2)
        Ok(stacked.flatten_from(3)?) // (B, H, W, num_pos_feats)
    }

    /// Evaluate the dense encoding only at the cross product `rows x cols`.
    ///
    /// This is the memory-efficient path used for `dense_input_embed`, which in the
    /// reference implementation is a full `(1, 256, H, W)` tensor at the *padded*
    /// image resolution. Only a sparse subset of that tensor is ever read (the point
    /// query grid), so we evaluate it analytically for a single rectangular padding
    /// mask instead of materialising the whole thing.
    ///
    /// Returns `(2 * num_pos_feats, rows.len() * cols.len())` laid out row-major over
    /// the `(row, col)` pairs.
    pub fn forward_grid(
        &self,
        rows: &[usize],
        cols: &[usize],
        content_h: usize,
        content_w: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        let half = self.num_pos_feats / 2;
        let dim_t = self.dim_t(dev)?;
        let dim_t = dim_t.to_vec1::<f32>()?;
        let eps = 1e-6f32;
        let scale = self.scale as f32;

        let n = rows.len() * cols.len();
        let channels = 2 * self.num_pos_feats;
        let mut data = vec![0f32; channels * n];

        let mut p = 0usize;
        for &r in rows {
            for &c in cols {
                let (y_cum, y_den) = if c < content_w {
                    (((r + 1).min(content_h)) as f32, content_h as f32)
                } else {
                    (0.0, 0.0)
                };
                let (x_cum, x_den) = if r < content_h {
                    (((c + 1).min(content_w)) as f32, content_w as f32)
                } else {
                    (0.0, 0.0)
                };
                let y_embed = y_cum / (y_den + eps) * scale;
                let x_embed = x_cum / (x_den + eps) * scale;
                for k in 0..half {
                    let py = y_embed / dim_t[2 * k];
                    let px = x_embed / dim_t[2 * k];
                    data[(2 * k) * n + p] = py.sin();
                    data[(2 * k + 1) * n + p] = py.cos();
                    data[(2 * half + 2 * k) * n + p] = px.sin();
                    data[(2 * half + 2 * k + 1) * n + p] = px.cos();
                }
                p += 1;
            }
        }
        Ok(Tensor::from_vec(data, (channels, n), dev)?)
    }
}

impl Default for PositionEmbeddingSine {
    fn default() -> Self {
        Self::new()
    }
}
