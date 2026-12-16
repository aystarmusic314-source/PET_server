//! VGG16-BN backbone and the `FeatsFusion` FPN.
//!
//! Port of `models/backbones/backbone_vgg.py` + `models/backbones/vgg.py`.
//!
//! The torchvision `vgg16_bn` feature extractor is split into four stages:
//! `features[:13]`, `[13:23]`, `[23:33]`, `[33:43]` (configuration `'D'` with
//! batch-norm, i.e. `conv3x3 -> bn -> relu` blocks separated by `maxpool`).

use anyhow::Result;
use candle_core::Tensor;

use super::ops::{Conv, ConvBn};
use super::weights::Weights;

/// A single operation inside a VGG stage.
enum Op {
    Cb(ConvBn),
    Pool,
}

fn run_ops(ops: &[Op], x: &Tensor) -> Result<Tensor> {
    let mut cur = x.clone();
    for op in ops {
        cur = match op {
            Op::Cb(cb) => cb.forward(&cur)?,
            Op::Pool => cur.max_pool2d_with_stride(2usize, 2usize)?,
        };
    }
    Ok(cur)
}

/// Load `{prefix}.{conv_idx}` (`Conv2d`) and `{prefix}.{conv_idx+1}` (`BatchNorm2d`).
fn load_conv_bn(w: &Weights, prefix: &str, conv_idx: usize) -> Result<ConvBn> {
    let bn = conv_idx + 1;
    ConvBn::new(
        w.get(&format!("{prefix}.{conv_idx}.weight"))?,
        w.get(&format!("{prefix}.{conv_idx}.bias"))?,
        w.get(&format!("{prefix}.{bn}.weight"))?,
        w.get(&format!("{prefix}.{bn}.bias"))?,
        w.get(&format!("{prefix}.{bn}.running_mean"))?,
        w.get(&format!("{prefix}.{bn}.running_var"))?,
    )
}

/// `body1 = features[:13]` -> `/2`, 128 channels.
fn load_body1(w: &Weights, prefix: &str) -> Result<Vec<Op>> {
    let p = format!("{prefix}.body1");
    Ok(vec![
        Op::Cb(load_conv_bn(w, &p, 0)?),
        Op::Cb(load_conv_bn(w, &p, 3)?),
        Op::Pool,
        Op::Cb(load_conv_bn(w, &p, 7)?),
        Op::Cb(load_conv_bn(w, &p, 10)?),
    ])
}

/// `body2/3/4 = features[13:23] / [23:33] / [33:43]` -> `/4`, `/8`, `/16`.
fn load_body_rest(w: &Weights, prefix: &str) -> Result<Vec<Op>> {
    Ok(vec![
        Op::Pool,
        Op::Cb(load_conv_bn(w, prefix, 1)?),
        Op::Cb(load_conv_bn(w, prefix, 4)?),
        Op::Cb(load_conv_bn(w, prefix, 7)?),
    ])
}

/// `FeatsFusion`: a small top-down FPN over the C3/C4/C5 pyramid levels.
struct Fpn {
    p5_1: Conv,
    p5_2: Conv,
    p4_1: Conv,
    p4_2: Conv,
    p3_1: Conv,
    p3_2: Conv,
}

impl Fpn {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let c = |name: &str, pad: usize| -> Result<Conv> {
            Ok(Conv::new(
                w.get(&format!("{prefix}.{name}.weight"))?,
                w.get(&format!("{prefix}.{name}.bias"))?,
                pad,
            )?)
        };
        Ok(Self {
            p5_1: c("P5_1", 0)?,
            p5_2: c("P5_2", 1)?,
            p4_1: c("P4_1", 0)?,
            p4_2: c("P4_2", 1)?,
            p3_1: c("P3_1", 0)?,
            p3_2: c("P3_2", 1)?,
        })
    }

    /// `inputs = (C3, C4, C5)` -> `(P3, P4, P5)`, nearest-neighbour upsampling.
    fn forward(&self, c3: &Tensor, c4: &Tensor, c5: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (_b, _c, c4h, c4w) = c4.dims4()?;
        let (_b, _c, c3h, c3w) = c3.dims4()?;

        let p5 = self.p5_1.forward(c5)?;
        let p5_up = p5.interpolate2d(c4h, c4w)?;
        let p5 = self.p5_2.forward(&p5)?;

        let p4 = self.p4_1.forward(c4)?;
        let p4 = p5_up.broadcast_add(&p4)?;
        let p4_up = p4.interpolate2d(c3h, c3w)?;
        let p4 = self.p4_2.forward(&p4)?;

        let p3 = self.p3_1.forward(c3)?;
        let p3 = p3.broadcast_add(&p4_up)?;
        let p3 = self.p3_2.forward(&p3)?;

        Ok((p3, p4, p5))
    }
}

/// The `BackboneBase_VGG(return_interm_layers=True)` module.
pub struct Backbone {
    body1: Vec<Op>,
    body2: Vec<Op>,
    body3: Vec<Op>,
    body4: Vec<Op>,
    fpn: Fpn,
}

impl Backbone {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            body1: load_body1(w, prefix)?,
            body2: load_body_rest(w, &format!("{prefix}.body2"))?,
            body3: load_body_rest(w, &format!("{prefix}.body3"))?,
            body4: load_body_rest(w, &format!("{prefix}.body4"))?,
            fpn: Fpn::load(w, &format!("{prefix}.fpn"))?,
        })
    }

    /// Returns the `4x` (`/4`) and `8x` (`/8`) fused feature maps.
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let x1 = run_ops(&self.body1, x)?;
        let x2 = run_ops(&self.body2, &x1)?;
        // The /2 feature map can be large (128 × 512 × 512 at 1024px input)
        // and is no longer needed once the /4 stage has completed.
        drop(x1);
        let x3 = run_ops(&self.body3, &x2)?;
        let x4 = run_ops(&self.body4, &x3)?;
        // fpn([feats[1], feats[2], feats[3]])
        let (p3, p4, _p5) = self.fpn.forward(&x2, &x3, &x4)?;
        Ok((p3, p4))
    }
}
