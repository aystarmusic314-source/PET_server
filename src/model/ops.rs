//! Small building blocks shared by the PET port: linear layers, convolutions,
//! batch-norm (eval mode) and multi-head attention.
//!
//! Everything works on candle tensors with PyTorch-compatible semantics.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops as nops;

/// LayerNorm epsilon used by PyTorch `nn.LayerNorm` (default 1e-5).
pub const LAYER_NORM_EPS: f32 = 1e-5;

/// BatchNorm2d epsilon (PyTorch default 1e-5).
pub const BATCH_NORM_EPS: f32 = 1e-5;

fn scalar(v: f32, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::new(v, dev)?)
}

/// PyTorch-like `nn.Linear`: `y = x @ W^T + b`.
///
/// `w` has shape `(out_features, in_features)` and `b` has shape `(out_features,)`.
pub fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    // `broadcast_matmul` lets a rank-2 weight be applied to a `(len, batch, dim)`
    // input, mirroring PyTorch's `F.linear` broadcasting.
    let y = x.broadcast_matmul(&w.t()?.contiguous()?)?;
    Ok(y.broadcast_add(b)?)
}

/// `nn.LayerNorm(d_model)` over the last dimension.
pub fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(nops::layer_norm(x, w, b, LAYER_NORM_EPS)?)
}

/// A convolution with a bias term. Weights follow the PyTorch layout
/// `(out_channels, in_channels / groups, kH, kW)`.
pub struct Conv {
    pub w: Tensor,
    /// Bias already reshaped to `(1, out_channels, 1, 1)`.
    pub b: Tensor,
    pub pad: usize,
}

impl Conv {
    pub fn new(w: Tensor, b: Tensor, pad: usize) -> Result<Self> {
        let out_ch = w.dim(0)?;
        Ok(Self {
            w,
            b: b.reshape((1, out_ch, 1, 1))?,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv2d(&self.w, self.pad, 1, 1, 1)?;
        Ok(y.broadcast_add(&self.b)?)
    }
}

/// `Conv2d -> BatchNorm2d -> ReLU` block (batch-norm in eval mode).
///
/// The batchnorm is folded into a per-channel affine transform so inference is
/// a single multiply-add.
pub struct ConvBn {
    pub conv: Conv,
    /// `(1, C, 1, 1)` scale factor `gamma / sqrt(running_var + eps)`.
    pub scale: Tensor,
    /// `(1, C, 1, 1)` shift `beta - running_mean * scale`.
    pub shift: Tensor,
}

impl ConvBn {
    pub fn new(
        conv_w: Tensor,
        conv_b: Tensor,
        bn_w: Tensor,
        bn_b: Tensor,
        bn_mean: Tensor,
        bn_var: Tensor,
    ) -> Result<Self> {
        let dev = bn_var.device();
        let ch = conv_w.dim(0)?;
        let var_eps = bn_var.broadcast_add(&scalar(BATCH_NORM_EPS, dev)?)?;
        let scale = bn_w.broadcast_div(&var_eps.sqrt()?)?; // (C,)
        let shift = bn_b.broadcast_sub(&bn_mean.broadcast_mul(&scale)?)?; // (C,)
        Ok(Self {
            conv: Conv::new(conv_w, conv_b, 1)?,
            scale: scale.reshape((1, ch, 1, 1))?,
            shift: shift.reshape((1, ch, 1, 1))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv.forward(x)?;
        let y = y.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?;
        Ok(y.relu()?)
    }
}

/// Multi-head attention with PyTorch `nn.MultiheadAttention` weight layout and
/// the "math" attention path (explicit softmax over `QK^T`).
///
/// Inputs use the PyTorch convention `(len, batch, d_model)`. `key_padding_mask`
/// is an additive `(batch, src_len)` float mask holding `0.0` for valid keys and
/// `-inf` for padded keys.
pub struct Mha {
    /// `(3 * d_model, d_model)`
    pub in_proj_weight: Tensor,
    /// `(3 * d_model,)`
    pub in_proj_bias: Tensor,
    /// `(d_model, d_model)`
    pub out_proj_weight: Tensor,
    /// `(d_model,)`
    pub out_proj_bias: Tensor,
    pub nhead: usize,
    pub head_dim: usize,
}

impl Mha {
    pub fn new(
        in_proj_weight: Tensor,
        in_proj_bias: Tensor,
        out_proj_weight: Tensor,
        out_proj_bias: Tensor,
        nhead: usize,
    ) -> Result<Self> {
        let d_model = in_proj_weight.dim(1)?;
        anyhow::ensure!(d_model % nhead == 0, "d_model must be divisible by nhead");
        Ok(Self {
            in_proj_weight,
            in_proj_bias,
            out_proj_weight,
            out_proj_bias,
            nhead,
            head_dim: d_model / nhead,
        })
    }

    /// `q`, `k`, `v` are `(len, batch, d_model)`.
    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        key_padding_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (lq, n, e) = q.dims3()?;
        let (lk, _, _) = k.dims3()?;
        let (lv, _, _) = v.dims3()?;

        let wq = self.in_proj_weight.narrow(0, 0, e)?;
        let wk = self.in_proj_weight.narrow(0, e, e)?;
        let wv = self.in_proj_weight.narrow(0, 2 * e, e)?;
        let bq = self.in_proj_bias.narrow(0, 0, e)?;
        let bk = self.in_proj_bias.narrow(0, e, e)?;
        let bv = self.in_proj_bias.narrow(0, 2 * e, e)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q = linear(q, &wq, &bq)?.affine(scale, 0.0)?;
        let k = linear(k, &wk, &bk)?;
        let v = linear(v, &wv, &bv)?;

        let q = self.to_heads(&q, lq, n)?;
        let k = self.to_heads(&k, lk, n)?;
        let v = self.to_heads(&v, lv, n)?;

        let attn = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
        let attn = match key_padding_mask {
            None => attn,
            Some(m) => {
                let s = m.dim(1)?;
                let m = m
                    .reshape((n, 1, s))?
                    .broadcast_as((n, self.nhead, s))?
                    .contiguous()?
                    .reshape((n * self.nhead, 1, s))?;
                attn.broadcast_add(&m)?
            }
        };
        let attn = nops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v)?;

        let out = out.transpose(0, 1)?.contiguous()?.reshape((lq, n, e))?;
        linear(&out, &self.out_proj_weight, &self.out_proj_bias)
    }

    fn to_heads(&self, t: &Tensor, len: usize, n: usize) -> Result<Tensor> {
        Ok(t.reshape((len, n * self.nhead, self.head_dim))?
            .transpose(0, 1)?
            .contiguous()?)
    }
}

/// Convert a `(batch, len)` `u8` padding mask (`1` = padded) into an additive
/// float mask: `0.0` for valid positions and `-inf` for padded ones.
pub fn additive_pad_mask(mask_u8: &Tensor) -> Result<Tensor> {
    let dev = mask_u8.device();
    let neg_inf = Tensor::full(f32::NEG_INFINITY, mask_u8.shape().clone(), dev)?;
    let zero = Tensor::zeros(mask_u8.shape(), DType::F32, dev)?;
    Ok(mask_u8.where_cond(&neg_inf, &zero)?)
}
