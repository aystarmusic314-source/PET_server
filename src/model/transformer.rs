//! Progressive-rectangle-window transformer encoder + decoder.
//!
//! Port of `models/transformer/prog_win_transformer.py`.

use anyhow::Result;
use candle_core::Tensor;

use super::ops::{self, Mha};
use super::window;
use super::weights::Weights;

/// `EncoderLayer` from `prog_win_transformer.py`.
pub struct EncoderLayer {
    self_attn: Mha,
    l1w: Tensor,
    l1b: Tensor,
    l2w: Tensor,
    l2b: Tensor,
    n1w: Tensor,
    n1b: Tensor,
    n2w: Tensor,
    n2b: Tensor,
}

impl EncoderLayer {
    fn load(w: &Weights, prefix: &str, nhead: usize) -> Result<Self> {
        let g = |s: &str| w.get(&format!("{prefix}.{s}"));
        Ok(Self {
            self_attn: load_mha(w, &format!("{prefix}.self_attn"), nhead)?,
            l1w: g("linear1.weight")?,
            l1b: g("linear1.bias")?,
            l2w: g("linear2.weight")?,
            l2b: g("linear2.bias")?,
            n1w: g("norm1.weight")?,
            n1b: g("norm1.bias")?,
            n2w: g("norm2.weight")?,
            n2b: g("norm2.bias")?,
        })
    }

    /// `key_padding_mask` is the additive `-inf` mask (`0.0` = valid).
    fn forward(
        &self,
        src: &Tensor,
        key_padding_mask: Option<&Tensor>,
        pos: &Tensor,
    ) -> Result<Tensor> {
        let qk = src.broadcast_add(pos)?;
        let src2 = self.self_attn.forward(&qk, &qk, src, key_padding_mask)?;
        let src = src.broadcast_add(&src2)?;
        let src = ops::layer_norm(&src, &self.n1w, &self.n1b)?;

        let src2 = ops::linear(&src, &self.l1w, &self.l1b)?.relu()?;
        let src2 = ops::linear(&src2, &self.l2w, &self.l2b)?;
        let src = src.broadcast_add(&src2)?;
        ops::layer_norm(&src, &self.n2w, &self.n2b)
    }
}

/// `WinEncoderTransformer`: four separately-windowed encoder layers.
pub struct WinEncoder {
    layers: Vec<EncoderLayer>,
}

/// `enc_win_list` from `PET.__init__` (stored as `(w, h)`, matching the source).
const ENC_WIN_LIST: [(usize, usize); 4] = [(32, 16), (32, 16), (16, 8), (16, 8)];

impl WinEncoder {
    pub fn load(w: &Weights, prefix: &str, nhead: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(ENC_WIN_LIST.len());
        for idx in 0..ENC_WIN_LIST.len() {
            layers.push(EncoderLayer::load(
                w,
                &format!("{prefix}.layers.{idx}"),
                nhead,
            )?);
        }
        Ok(Self { layers })
    }

    /// `src`, `pos_embed`: `(B, C, H, W)`; `mask`: `(B, H, W)` `u8` (`1` = pad).
    pub fn forward(&self, src: &Tensor, pos_embed: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (_b, _c, h, w) = src.dims4()?;
        let mut memory = src.clone();
        for (idx, (win_w, win_h)) in ENC_WIN_LIST.iter().enumerate() {
            // NOTE: the reference does `enc_win_w, enc_win_h = enc_win_size`, so the
            // stored tuple is `(w, h)`.
            let (m_win, pos_win, mask_win) =
                window::enc_win_partition(&memory, pos_embed, mask, *win_h, *win_w)?;
            let add = ops::additive_pad_mask(&mask_win)?;
            let out = self.layers[idx].forward(&m_win, Some(&add), &pos_win)?;
            memory = window::enc_win_partition_reverse(&out, *win_h, *win_w, h, w)?;
        }
        Ok(memory)
    }
}

/// `DecoderLayer` from `prog_win_transformer.py`.
pub struct DecoderLayer {
    self_attn: Mha,
    multihead_attn: Mha,
    l1w: Tensor,
    l1b: Tensor,
    l2w: Tensor,
    l2b: Tensor,
    n1w: Tensor,
    n1b: Tensor,
    n2w: Tensor,
    n2b: Tensor,
    n3w: Tensor,
    n3b: Tensor,
}

impl DecoderLayer {
    fn load(w: &Weights, prefix: &str, nhead: usize) -> Result<Self> {
        let g = |s: &str| w.get(&format!("{prefix}.{s}"));
        Ok(Self {
            self_attn: load_mha(w, &format!("{prefix}.self_attn"), nhead)?,
            multihead_attn: load_mha(w, &format!("{prefix}.multihead_attn"), nhead)?,
            l1w: g("linear1.weight")?,
            l1b: g("linear1.bias")?,
            l2w: g("linear2.weight")?,
            l2b: g("linear2.bias")?,
            n1w: g("norm1.weight")?,
            n1b: g("norm1.bias")?,
            n2w: g("norm2.weight")?,
            n2b: g("norm2.bias")?,
            n3w: g("norm3.weight")?,
            n3b: g("norm3.bias")?,
        })
    }

    fn forward(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        memory_key_padding_mask: Option<&Tensor>,
        pos: &Tensor,
        query_pos: &Tensor,
    ) -> Result<Tensor> {
        // decoder self attention
        let qk = tgt.broadcast_add(query_pos)?;
        let tgt2 = self.self_attn.forward(&qk, &qk, tgt, None)?;
        let tgt = tgt.broadcast_add(&tgt2)?;
        let tgt = ops::layer_norm(&tgt, &self.n1w, &self.n1b)?;

        // decoder cross attention
        let q = tgt.broadcast_add(query_pos)?;
        let k = memory.broadcast_add(pos)?;
        let tgt2 = self
            .multihead_attn
            .forward(&q, &k, memory, memory_key_padding_mask)?;
        let tgt = tgt.broadcast_add(&tgt2)?;
        let tgt = ops::layer_norm(&tgt, &self.n2w, &self.n2b)?;

        // feed-forward
        let tgt2 = ops::linear(&tgt, &self.l1w, &self.l1b)?.relu()?;
        let tgt2 = ops::linear(&tgt2, &self.l2w, &self.l2b)?;
        let tgt = tgt.broadcast_add(&tgt2)?;
        ops::layer_norm(&tgt, &self.n3w, &self.n3b)
    }
}

/// `TransformerDecoder(..., return_intermediate=True)` with the final `LayerNorm`.
pub struct WinDecoder {
    layers: Vec<DecoderLayer>,
    norm_w: Tensor,
    norm_b: Tensor,
}

impl WinDecoder {
    pub fn load(w: &Weights, prefix: &str, nhead: usize, num_layers: usize) -> Result<Self> {
        // `norm` lives at the decoder transformer level (`...transformer.decoder.norm`).
        let mut layers = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            layers.push(DecoderLayer::load(
                w,
                &format!("{prefix}.layers.{idx}"),
                nhead,
            )?);
        }
        Ok(Self {
            layers,
            norm_w: w.get(&format!("{prefix}.norm.weight"))?,
            norm_b: w.get(&format!("{prefix}.norm.bias"))?,
        })
    }

    /// `tgt`: `(L, N, E)`, `memory`: `(S, N, E)`, `pos`/`query_pos`: `(., N, E)`.
    /// Returns the stacked intermediate outputs `(num_layer, L, N, E)`.
    pub fn forward(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        memory_key_padding_mask: Option<&Tensor>,
        pos: &Tensor,
        query_pos: &Tensor,
    ) -> Result<Tensor> {
        let mut output = tgt.clone();
        let mut intermediate = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            output = layer.forward(&output, memory, memory_key_padding_mask, pos, query_pos)?;
            intermediate.push(ops::layer_norm(&output, &self.norm_w, &self.norm_b)?);
        }
        // `output = self.norm(output); intermediate.pop(); intermediate.append(output)`
        let output = ops::layer_norm(&output, &self.norm_w, &self.norm_b)?;
        intermediate.pop();
        intermediate.push(output);
        Ok(Tensor::stack(&intermediate, 0)?)
    }
}

fn load_mha(w: &Weights, prefix: &str, nhead: usize) -> Result<Mha> {
    Mha::new(
        w.get(&format!("{prefix}.in_proj_weight"))?,
        w.get(&format!("{prefix}.in_proj_bias"))?,
        w.get(&format!("{prefix}.out_proj.weight"))?,
        w.get(&format!("{prefix}.out_proj.bias"))?,
        nhead,
    )
}
