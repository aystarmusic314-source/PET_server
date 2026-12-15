//! Thin accessor over a safetensors checkpoint so modules can pull the exact
//! parameter names produced by the PyTorch reference implementation.

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};

pub struct Weights {
    map: std::collections::HashMap<String, Tensor>,
}

impl Weights {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let map = candle_core::safetensors::load(path, device)?;
        Ok(Self { map })
    }

    /// Fetch a parameter by its full PyTorch name.
    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.map
            .get(name)
            .cloned()
            .with_context(|| format!("missing weight `{name}`"))
    }
}
