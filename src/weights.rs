use crate::device::{Buffer, Device};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{fs::File, path::Path};

pub const HIDDEN: usize = 5120;
pub const INTERMEDIATE: usize = 17408;
pub const VOCAB: usize = 248320;

pub struct Projection {
    pub weight: Buffer,
    pub scales: Buffer,
    #[cfg(feature = "deep-gemm")]
    pub scales_fp32: Buffer,
    pub input: usize,
    pub output: usize,
}

pub enum Attention {
    Delta {
        ba: Buffer,
        conv: Buffer,
        decay: Buffer,
        bias: Buffer,
        norm: Buffer,
    },
    Full {
        query: Buffer,
        key: Buffer,
    },
}

pub struct Layer {
    pub pre: Buffer,
    pub post: Buffer,
    pub input: Projection,
    pub output: Projection,
    pub attention: Attention,
    pub up: Projection,
    pub down: Projection,
}

pub struct Weights {
    pub embedding: Buffer,
    pub layers: Vec<Layer>,
    pub norm: Buffer,
    pub head: Buffer,
}

struct Shard<'a> {
    gpu: &'a Device,
    tensors: SafeTensors<'a>,
    prefix: String,
}

impl Shard<'_> {
    fn copy(
        &self,
        dst: &Buffer,
        offset: usize,
        key: &str,
        shape: &[usize],
        dtype: Dtype,
    ) -> Result<()> {
        let name = format!("{}{key}", self.prefix);
        let view = self.tensors.tensor(&name)?;
        ensure!(
            view.dtype() == dtype && view.shape() == shape,
            "invalid tensor {name}: expected {dtype:?} {shape:?}"
        );
        dst.upload(offset, view.data())
    }

    fn bf16(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let dst = self.gpu.buffer(2 * shape.iter().product::<usize>())?;
        self.copy(&dst, 0, name, shape, Dtype::BF16)?;
        Ok(dst)
    }

    // Concatenate projection rows and the corresponding rows of 128x128 scales
    // directly on the device. No dequantized copy of the checkpoint is needed.
    fn projection(&self, input: usize, parts: &[(&str, usize)]) -> Result<Projection> {
        let output = parts.iter().map(|part| part.1).sum::<usize>();
        let weight = self.gpu.buffer(input * output)?;
        let scales = self.gpu.buffer(input * output / 8192)?;
        #[cfg(feature = "deep-gemm")]
        let scales_fp32 = self.gpu.buffer(2 * scales.size())?;
        let mut offset = 0;
        for &(name, rows) in parts {
            self.copy(
                &weight,
                offset,
                &format!("{name}.weight"),
                &[rows, input],
                Dtype::F8_E4M3,
            )?;
            self.copy(
                &scales,
                offset / 8192,
                &format!("{name}.weight_scale_inv"),
                &[rows / 128, input / 128],
                Dtype::BF16,
            )?;
            #[cfg(feature = "deep-gemm")]
            {
                let tensor = self
                    .tensors
                    .tensor(&format!("{}{name}.weight_scale_inv", self.prefix))?;
                let words = tensor
                    .data()
                    .chunks_exact(2)
                    .flat_map(|pair| [0, 0, pair[0], pair[1]])
                    .collect::<Vec<_>>();
                scales_fp32.upload(offset / 4096, &words)?;
            }
            offset += rows * input;
        }
        Ok(Projection {
            weight,
            scales,
            #[cfg(feature = "deep-gemm")]
            scales_fp32,
            input,
            output,
        })
    }

    fn layer(&self, full: bool) -> Result<Layer> {
        let (attention, input, output) = if full {
            let attention = Attention::Full {
                query: self.bf16("self_attn.q_norm.weight", &[256])?,
                key: self.bf16("self_attn.k_norm.weight", &[256])?,
            };
            (
                attention,
                self.projection(
                    HIDDEN,
                    &[
                        ("self_attn.q_proj", 12288),
                        ("self_attn.k_proj", 1024),
                        ("self_attn.v_proj", 1024),
                    ],
                )?,
                self.projection(6144, &[("self_attn.o_proj", HIDDEN)])?,
            )
        } else {
            let ba = self.gpu.buffer(96 * HIDDEN * 2)?;
            self.copy(
                &ba,
                0,
                "linear_attn.in_proj_b.weight",
                &[48, HIDDEN],
                Dtype::BF16,
            )?;
            self.copy(
                &ba,
                48 * HIDDEN * 2,
                "linear_attn.in_proj_a.weight",
                &[48, HIDDEN],
                Dtype::BF16,
            )?;
            // The kernels read one contiguous plane per history tap.
            let name = format!("{}linear_attn.conv1d.weight", self.prefix);
            let taps = self.tensors.tensor(&name)?;
            ensure!(
                taps.shape() == [10240, 1, 4] && taps.dtype() == Dtype::BF16,
                "invalid {name}"
            );
            let conv = self.gpu.buffer(taps.data().len())?;
            let mut packed = vec![0u8; conv.size()];
            for (channel, bytes) in taps.data().chunks_exact(8).enumerate() {
                for (tap, pair) in bytes.chunks_exact(2).enumerate() {
                    let offset = (tap * 10240 + channel) * 2;
                    packed[offset..offset + 2].copy_from_slice(pair);
                }
            }
            conv.upload(0, &packed)?;
            let attention = Attention::Delta {
                ba,
                conv,
                decay: self.bf16("linear_attn.A_log", &[48])?,
                bias: self.bf16("linear_attn.dt_bias", &[48])?,
                norm: self.bf16("linear_attn.norm.weight", &[128])?,
            };
            (
                attention,
                self.projection(
                    HIDDEN,
                    &[
                        ("linear_attn.in_proj_qkv", 10240),
                        ("linear_attn.in_proj_z", 6144),
                    ],
                )?,
                self.projection(6144, &[("linear_attn.out_proj", HIDDEN)])?,
            )
        };
        Ok(Layer {
            attention,
            input,
            output,
            pre: self.bf16("input_layernorm.weight", &[HIDDEN])?,
            post: self.bf16("post_attention_layernorm.weight", &[HIDDEN])?,
            up: self.projection(
                HIDDEN,
                &[
                    ("mlp.gate_proj", INTERMEDIATE),
                    ("mlp.up_proj", INTERMEDIATE),
                ],
            )?,
            down: self.projection(INTERMEDIATE, &[("mlp.down_proj", HIDDEN)])?,
        })
    }
}

fn map(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // The checkpoint is immutable during the synchronous upload of this shard.
    Ok(unsafe { Mmap::map(&file)? })
}

impl Weights {
    pub fn load(gpu: &Device, path: &Path) -> Result<Self> {
        let outside = map(&path.join("outside.safetensors"))?;
        let common = Shard {
            gpu,
            tensors: SafeTensors::deserialize(&outside)?,
            prefix: String::new(),
        };
        let embedding =
            common.bf16("model.language_model.embed_tokens.weight", &[VOCAB, HIDDEN])?;
        let head = common.bf16("lm_head.weight", &[VOCAB, HIDDEN])?;
        let norm = common.bf16("model.language_model.norm.weight", &[HIDDEN])?;
        let mut layers = Vec::with_capacity(64);
        for index in 0..64 {
            let image = map(&path.join(format!("layers-{index}.safetensors")))?;
            let shard = Shard {
                gpu,
                tensors: SafeTensors::deserialize(&image)?,
                prefix: format!("model.language_model.layers.{index}."),
            };
            layers.push(
                shard
                    .layer(index % 4 == 3)
                    .with_context(|| format!("layer {index}"))?,
            );
        }
        Ok(Self {
            embedding,
            layers,
            norm,
            head,
        })
    }
}
