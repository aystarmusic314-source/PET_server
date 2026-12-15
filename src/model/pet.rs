//! PET (`Point quEry Transformer`) assembly and single-image inference.
//!
//! Port of `models/pet.py` (`PET` + `BasePETCount`) restricted to the test-time
//! path: no criterion, matcher or training code is needed.
//!
//! The checkpoint prefixes used here are the ones present in
//! `PET_Finetuned.safetensors`:
//!
//! * `backbone.0.*`                          - VGG16-BN + FPN
//! * `input_proj.{0,1}.*`                    - 1x1 projections to 256 channels
//! * `context_encoder.encoder.*`             - progressive-window encoder
//! * `quadtree_splitter.1.*`                 - 1x1 conv after the average pool
//! * `quadtree_sparse.transformer.decoder.*` - shared point-query decoder
//! * `quadtree_{sparse,dense}.{class,coord}_embed.*`
//!
//! The two point-query branches **share** the transformer decoder weights, so the
//! decoder is loaded once and its weights are re-used by both branches.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops as nops;

use super::backbone::Backbone;
use super::ops::{self, Conv};
use super::pos_encoding::PositionEmbeddingSine;
use super::transformer::{WinDecoder, WinEncoder};
use super::weights::Weights;
use super::window;

const HIDDEN: usize = 256;
const NHEAD: usize = 8;
const DEC_LAYERS: usize = 2;

/// `QuadTree` splitter kernel derived from `context_patch = (128, 64)` at the
/// `8x` resolution: `context_w = 128 / 8`, `context_h = 64 / 8`.
const SPLIT_KERNEL_H: usize = 8;
const SPLIT_KERNEL_W: usize = 16;

/// `nn.Linear` head with the PyTorch `(out, in)` / `(out,)` weight layout.
struct LinearHead {
    w: Tensor,
    b: Tensor,
}

impl LinearHead {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{prefix}.weight"))?,
            b: w.get(&format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        ops::linear(x, &self.w, &self.b)
    }
}

/// `MLP(input_dim, hidden_dim, output_dim, num_layers)` with ReLU on every layer
/// but the last.
struct Mlp {
    layers: Vec<(Tensor, Tensor)>,
}

impl Mlp {
    fn load(w: &Weights, prefix: &str, num_layers: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push((
                w.get(&format!("{prefix}.layers.{i}.weight"))?,
                w.get(&format!("{prefix}.layers.{i}.bias"))?,
            ));
        }
        Ok(Self { layers })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let last = self.layers.len() - 1;
        let mut cur = x.clone();
        for (i, (w, b)) in self.layers.iter().enumerate() {
            cur = ops::linear(&cur, w, b)?;
            if i < last {
                cur = cur.relu()?;
            }
        }
        Ok(cur)
    }
}

/// One `BasePETCount` branch (sparse or dense), minus the shared transformer.
struct Branch {
    /// Point-query stride: `8` for sparse, `4` for dense.
    pq_stride: usize,
    class: LinearHead,
    coord: Mlp,
    dec_win_w: usize,
    dec_win_h: usize,
}

pub struct Pet {
    backbone: Backbone,
    pos_embed: PositionEmbeddingSine,
    proj_4x: Conv,
    proj_8x: Conv,
    encoder: WinEncoder,
    splitter: Conv,
    decoder: WinDecoder,
    sparse: Branch,
    dense: Branch,
}

impl Pet {
    pub fn load(w: &Weights) -> Result<Self> {
        Ok(Self {
            backbone: Backbone::load(w, "backbone.0")?,
            pos_embed: PositionEmbeddingSine::new(),
            proj_4x: Conv::new(
                w.get("input_proj.0.weight")?,
                w.get("input_proj.0.bias")?,
                0,
            )?,
            proj_8x: Conv::new(
                w.get("input_proj.1.weight")?,
                w.get("input_proj.1.bias")?,
                0,
            )?,
            encoder: WinEncoder::load(w, "context_encoder.encoder", NHEAD)?,
            splitter: Conv::new(
                w.get("quadtree_splitter.1.weight")?,
                w.get("quadtree_splitter.1.bias")?,
                0,
            )?,
            // Both branches share these decoder weights.
            decoder: WinDecoder::load(
                w,
                "quadtree_sparse.transformer.decoder",
                NHEAD,
                DEC_LAYERS,
            )?,
            sparse: Branch {
                pq_stride: 8,
                class: LinearHead::load(w, "quadtree_sparse.class_embed")?,
                coord: Mlp::load(w, "quadtree_sparse.coord_embed", 3)?,
                dec_win_w: 16,
                dec_win_h: 8,
            },
            dense: Branch {
                pq_stride: 4,
                class: LinearHead::load(w, "quadtree_dense.class_embed")?,
                coord: Mlp::load(w, "quadtree_dense.coord_embed", 3)?,
                dec_win_w: 8,
                dec_win_h: 4,
            },
        })
    }

    /// Run inference on a padded, normalized image.
    ///
    /// * `img`: `(1, 3, H, W)` both padded to multiples of 256.
    /// * `mask`: `(1, H, W)` `u8` with `1` marking padded pixels.
    /// * `content_h` / `content_w`: the unpadded image size (top-left rectangle).
    ///
    /// Returns the predicted head points as `(x, y)` in *padded-image pixels*,
    /// x being the column. The caller is responsible for clipping/scaling them
    /// back to the original image.
    pub fn infer(
        &self,
        img: &Tensor,
        mask: &Tensor,
        content_h: usize,
        content_w: usize,
    ) -> Result<Vec<[f32; 2]>> {
        let (_b, _c, img_h, img_w) = img.dims4()?;
        let dev = img.device();

        // --- backbone + feature projection -------------------------------
        let (p3, p4) = self.backbone.forward(img)?; // 4x, 8x
        let f4 = self.proj_4x.forward(&p3)?;
        let f8 = self.proj_8x.forward(&p4)?;
        let feats = [f4, f8];

        // --- position encoding at the 8x resolution ----------------------
        let (_b, _c, h8, w8) = feats[1].dims4()?;
        let mask8 = downsample_mask(mask, h8, w8)?;
        let pos8 = self.pos_embed.forward(&mask8, dev)?;

        // --- context encoding --------------------------------------------
        let encode_src = self.encoder.forward(&feats[1], &pos8, &mask8)?;

        // --- quadtree splitter -------------------------------------------
        let pooled = encode_src.avg_pool2d_with_stride(
            (SPLIT_KERNEL_H, SPLIT_KERNEL_W),
            (SPLIT_KERNEL_H, SPLIT_KERNEL_W),
        )?;
        let split = nops::sigmoid(&self.splitter.forward(&pooled)?)?; // (1, 1, h8/8, w8/16)

        let sp_h = h8;
        let sp_w = w8;
        let ds_h = h8 * 2;
        let ds_w = w8 * 2;
        // `split_map_sparse = 1 - interpolate(split, (sp_h, sp_w))`
        let split_sparse = split
            .interpolate2d(sp_h, sp_w)?
            .affine(-1.0, 1.0)?
            .contiguous()?;
        let split_dense = split.interpolate2d(ds_h, ds_w)?.contiguous()?;

        // --- point-query branches ----------------------------------------
        // Sequential concatenation matches the reference `torch.cat(..., dim=1)`
        // with the sparse branch first.
        let mut points = self.run_branch(
            &self.sparse,
            &feats[1],
            &encode_src,
            &pos8,
            &mask8,
            &split_sparse,
            img_h,
            img_w,
            content_h,
            content_w,
            dev,
        )?;
        points.extend(self.run_branch(
            &self.dense,
            &feats[0],
            &encode_src,
            &pos8,
            &mask8,
            &split_dense,
            img_h,
            img_w,
            content_h,
            content_w,
            dev,
        )?);
        Ok(points)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_branch(
        &self,
        br: &Branch,
        feat: &Tensor,
        encode_src: &Tensor,
        pos8: &Tensor,
        mask8: &Tensor,
        div: &Tensor,
        img_h: usize,
        img_w: usize,
        content_h: usize,
        content_w: usize,
        dev: &Device,
    ) -> Result<Vec<[f32; 2]>> {
        let stride = br.pq_stride;

        // `shape = (image_shape + stride // 2 - 1) // stride`
        let sh = (img_h + stride / 2 - 1) / stride;
        let sw = (img_w + stride / 2 - 1) / stride;

        // Point-query coordinates in padded-image pixels:
        // `shift = ((arange(n) + 0.5) * stride).long()`
        let shift_x: Vec<usize> = (0..sw)
            .map(|j| ((j as f64 + 0.5) * stride as f64) as usize)
            .collect();
        let shift_y: Vec<usize> = (0..sh)
            .map(|i| ((i as f64 + 0.5) * stride as f64) as usize)
            .collect();

        // --- query embedding from the dense sine positional encoding ------
        let query_embed =
            self.pos_embed
                .forward_grid(&shift_y, &shift_x, content_h, content_w, dev)?; // (256, sh*sw)
        let query_embed = query_embed
            .reshape((1, HIDDEN, sh, sw))?
            .contiguous()?;

        // --- query features (equivalent to nearest interpolation) --------
        let row_idx: Vec<u32> = shift_y.iter().map(|&v| (v / stride) as u32).collect();
        let col_idx: Vec<u32> = shift_x.iter().map(|&v| (v / stride) as u32).collect();
        let row_t = Tensor::from_vec(row_idx, (sh,), dev)?;
        let col_t = Tensor::from_vec(col_idx, (sw,), dev)?;
        let query_feats = feat
            .index_select(&row_t, 2)?
            .index_select(&col_t, 3)?
            .contiguous()?; // (1, 256, sh, sw)

        // `points_queries.reshape(h, w, 2).permute(2, 0, 1).unsqueeze(0)`
        let mut pq = vec![0f32; 2 * sh * sw];
        for i in 0..sh {
            for j in 0..sw {
                pq[i * sw + j] = shift_y[i] as f32;
                pq[sh * sw + i * sw + j] = shift_x[j] as f32;
            }
        }
        let pq = Tensor::from_vec(pq, (1usize, 2usize, sh, sw), dev)?;

        // --- window-rize the query tensors --------------------------------
        let qe_win = window::window_partition(&query_embed, br.dec_win_h, br.dec_win_w)?;
        let qf_win = window::window_partition(&query_feats, br.dec_win_h, br.dec_win_w)?;
        let pq_win = window::window_partition(&pq, br.dec_win_h, br.dec_win_w)?;

        // --- dynamic point-query generation -------------------------------
        // `div` is already `(B, 1, H, W)`; the reference reshapes the flat
        // `(B, H*W)` split map and adds the channel axis before windowing.
        let div_win = window::window_partition(div, br.dec_win_h, br.dec_win_w)?; // (E, nw, 1)
        let (e_cnt, num_win, _) = div_win.dims3()?;

        // `valid_div = (div_win > 0.5).sum(dim=0)[:, 0]; v_idx = valid_div > 0`
        // Evaluated on the host so that NaN compares as `false` (PyTorch semantics).
        let vals = div_win.flatten_all()?.to_vec1::<f32>()?;
        let mut idx: Vec<u32> = Vec::new();
        for w in 0..num_win {
            let mut valid = false;
            for e in 0..e_cnt {
                if vals[e * num_win + w] > 0.5 {
                    valid = true;
                    break;
                }
            }
            if valid {
                idx.push(w as u32);
            }
        }
        if idx.is_empty() {
            return Ok(Vec::new());
        }
        let nv = idx.len();
        let idx_t = Tensor::from_vec(idx, (nv,), dev)?;

        let qe_sel = qe_win.index_select(&idx_t, 1)?.contiguous()?; // (E, nv, 256)
        let qf_sel = qf_win.index_select(&idx_t, 1)?.contiguous()?;
        let pq_sel = pq_win
            .index_select(&idx_t, 1)?
            .contiguous()?
            .reshape((e_cnt * nv, 2))?;

        // --- memory windows over the shared context encoding ---------------
        let div_ratio = if stride == 8 { 1 } else { 2 };
        let mem_wh = br.dec_win_h / div_ratio;
        let mem_ww = br.dec_win_w / div_ratio;
        let (mem_win, pos_win, mask_win) =
            window::enc_win_partition(encode_src, pos8, mask8, mem_wh, mem_ww)?;

        let mem_sel = mem_win.index_select(&idx_t, 1)?.contiguous()?;
        let pos_sel = pos_win.index_select(&idx_t, 1)?.contiguous()?;
        let msk_sel = mask_win.index_select(&idx_t, 0)?.contiguous()?;
        let add = ops::additive_pad_mask(&msk_sel)?;

        // --- decoder ------------------------------------------------------
        let hs = self
            .decoder
            .forward(&qf_sel, &mem_sel, Some(&add), &pos_sel, &qe_sel)?;
        let (nl, e, nvw, c) = hs.dims4()?;
        let hs = hs.reshape((nl, e * nvw, c))?; // (num_layer, N, 256)

        // --- prediction ---------------------------------------------------
        let cls = br.class.forward(&hs)?; // (nl, N, 2)
        let off = br.coord.forward(&hs)?; // (nl, N, 2)
        let off = nops::sigmoid(&off)?.affine(2.0, -1.0)?; // (sigmoid - 0.5) * 2

        // Normalize the point-query coordinates to 0~1.
        let pq_rows = pq_sel.narrow(1, 0, 1)?.affine(1.0 / img_h as f64, 0.0)?;
        let pq_cols = pq_sel.narrow(1, 1, 1)?.affine(1.0 / img_w as f64, 0.0)?;
        let pq_norm = Tensor::cat(&[&pq_rows, &pq_cols], 1)?.contiguous()?;

        // Rescale the offset range during testing.
        let oh = off
            .narrow(2, 0, 1)?
            .affine(1.0 / (img_h as f64 / 256.0), 0.0)?;
        let ow = off
            .narrow(2, 1, 1)?
            .affine(1.0 / (img_w as f64 / 256.0), 0.0)?;
        let off = Tensor::cat(&[&oh, &ow], 2)?.contiguous()?; // (nl, N, 2)

        // `*-1` selects the final decoder layer.
        let off_last = off.narrow(0, nl - 1, 1)?.squeeze(0)?; // (N, 2)
        let logits = cls.narrow(0, nl - 1, 1)?.squeeze(0)?; // (N, 2)

        // `outputs_points = outputs_offsets[-1] + points_queries`
        let pred_points = off_last.broadcast_add(&pq_norm)?.contiguous()?; // (N, 2)
        // `softmax(pred_logits, -1)[..., 1] > thrs`
        let probs = nops::softmax_last_dim(&logits)?;
        let p1 = probs.narrow(1, 1, 1)?.squeeze(1)?.contiguous()?; // (N,)

        let pts = pred_points.to_vec2::<f32>()?;
        let scores = p1.to_vec1::<f32>()?;
        let mut out = Vec::new();
        for n in 0..scores.len() {
            if scores[n] > 0.5 {
                // `pred_points[:, 0] *= img_h`, `pred_points[:, 1] *= img_w`
                out.push([pts[n][1] * img_w as f32, pts[n][0] * img_h as f32]);
            }
        }
        Ok(out)
    }
}

/// `F.interpolate(mask[None].float(), size=(h, w)).to(bool)[0]` with nearest
/// neighbour sampling (identical index formula in candle).
fn downsample_mask(mask: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let m = mask.unsqueeze(1)?.to_dtype(DType::F32)?; // (B, 1, H, W)
    let m = m.interpolate2d(h, w)?; // (B, 1, h, w)
    Ok(m.gt(0.5f32)?.squeeze(1)?.contiguous()?) // (B, h, w) u8
}
