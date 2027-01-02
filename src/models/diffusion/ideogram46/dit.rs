//! Ideogram 4.6 dev single-stream diffusion transformer.

use super::{
    ADALN_DIM, EMBED, FFN, FINAL_NORM_EPS, HEADS, HEAD_DIM, IN_CHANNELS, LAYERS, LLM_FEATURES,
    NORM_EPS, REF_CHANNELS,
};
use crate::compute::linear::{LinearBinding, LinearExecutor, LinearId, LinearMode};
use crate::compute::ComputePolicy;
use crate::core::{
    tensor::{GGMLType, TensorSource},
    thread_pool::ComputePool,
};
use crate::models::diffusion::common::require_finite;
use crate::ops::kernel::Weight;
use crate::ops::nn::{attention_online, load_float_values, rms_norm_rows, AttentionSpec};
use crate::ops::{rms_norm_inplace, silu_inplace};
use std::{cell::RefCell, collections::HashMap, sync::Arc};

const LINEAR_ROWS: usize = 128;

pub(crate) struct SequenceLayout {
    pub num_text: usize,
    pub reference_grids: Vec<(usize, usize)>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl SequenceLayout {
    pub(crate) fn num_refs(&self) -> usize {
        self.reference_grids
            .iter()
            .map(|(height, width)| height * width)
            .sum()
    }

    pub(crate) fn num_images(&self) -> usize {
        self.grid_h * self.grid_w
    }

    pub(crate) fn len(&self) -> usize {
        self.num_text + self.num_refs() + self.num_images()
    }

    pub(crate) fn positions(&self) -> Vec<[usize; 3]> {
        let mut positions = Vec::with_capacity(self.len());
        for index in 0..self.num_text {
            positions.push([index, index, index]);
        }
        let mut next_start = 0usize;
        for &(grid_h, grid_w) in &self.reference_grids {
            let offset = next_start + 1;
            for row in 0..grid_h {
                for col in 0..grid_w {
                    positions.push([offset, offset + row, offset + col]);
                }
            }
            next_start = offset + grid_h.max(grid_w);
        }
        if !self.reference_grids.is_empty() {
            let min_value = positions[self.num_text..]
                .iter()
                .flat_map(|position| position.iter())
                .copied()
                .min()
                .unwrap_or(0);
            for position in &mut positions[self.num_text..] {
                for axis in position {
                    *axis = *axis - min_value + self.num_text;
                }
            }
        }
        for row in 0..self.grid_h {
            for col in 0..self.grid_w {
                positions.push([
                    super::IMAGE_POSITION_OFFSET,
                    super::IMAGE_POSITION_OFFSET + row,
                    super::IMAGE_POSITION_OFFSET + col,
                ]);
            }
        }
        positions
    }
}

pub(crate) fn matrix_specs() -> Vec<(String, usize, usize)> {
    let mut matrices = vec![
        ("input_proj.weight".into(), IN_CHANNELS, EMBED),
        ("ref_latent_proj.weight".into(), REF_CHANNELS, EMBED),
        ("llm_cond_proj.weight".into(), LLM_FEATURES, EMBED),
        ("t_embedding.mlp_in.weight".into(), EMBED, EMBED),
        ("t_embedding.mlp_out.weight".into(), EMBED, EMBED),
        ("adaln_proj.weight".into(), EMBED, ADALN_DIM),
        (
            "final_layer.adaln_modulation.weight".into(),
            ADALN_DIM,
            EMBED,
        ),
        ("final_layer.linear.weight".into(), EMBED, IN_CHANNELS),
    ];
    for layer in 0..LAYERS {
        let prefix = format!("layers.{layer}");
        for (suffix, n_in, n_out) in [
            ("attention.qkv.weight", EMBED, 3 * EMBED),
            ("attention.o.weight", EMBED, EMBED),
            ("feed_forward.w1.weight", EMBED, FFN),
            ("feed_forward.w2.weight", FFN, EMBED),
            ("feed_forward.w3.weight", EMBED, FFN),
            ("adaln_modulation.weight", ADALN_DIM, 4 * EMBED),
        ] {
            matrices.push((format!("{prefix}.{suffix}"), n_in, n_out));
        }
    }
    matrices
}

struct BlockVectors {
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    attention_norm1: Vec<f32>,
    attention_norm2: Vec<f32>,
    ffn_norm1: Vec<f32>,
    ffn_norm2: Vec<f32>,
    adaln_bias: Vec<f32>,
}

struct Vectors {
    llm_cond_norm: Vec<f32>,
    input_bias: Vec<f32>,
    ref_bias: Vec<f32>,
    llm_bias: Vec<f32>,
    time_in_bias: Vec<f32>,
    time_out_bias: Vec<f32>,
    adaln_bias: Vec<f32>,
    final_adaln_bias: Vec<f32>,
    final_linear_bias: Vec<f32>,
    image_indicator: Vec<f32>,
    ref_indicator: Vec<f32>,
    blocks: Vec<BlockVectors>,
}

pub(crate) struct Ideogram46Dit {
    /// Keeps the mmap alive for the `'static` weight slices.
    _source: Arc<dyn TensorSource>,
    pool: Arc<ComputePool>,
    matrices: Vec<(String, Weight<'static>)>,
    vectors: Vectors,
    inv_freq: [f32; HEAD_DIM / 2],
}

impl Ideogram46Dit {
    pub(crate) fn load(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        validate_dit(source.as_ref())?;
        let matrices = matrix_specs()
            .into_iter()
            .map(|(name, n_in, n_out)| {
                let weight =
                    crate::core::loader::load_static_weight(source.as_ref(), &name, n_in, n_out);
                (name, weight)
            })
            .collect();
        let vector = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            load_float_values(source.as_ref(), name, &[len as u64])
        };
        let indicator = |name: &str| -> Result<Vec<f32>, String> {
            load_float_values(source.as_ref(), name, &[EMBED as u64, 2])
        };
        let mut blocks = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let prefix = format!("layers.{layer}");
            blocks.push(BlockVectors {
                norm_q: vector(&format!("{prefix}.attention.norm_q.weight"), HEAD_DIM)?,
                norm_k: vector(&format!("{prefix}.attention.norm_k.weight"), HEAD_DIM)?,
                attention_norm1: vector(&format!("{prefix}.attention_norm1.weight"), EMBED)?,
                attention_norm2: vector(&format!("{prefix}.attention_norm2.weight"), EMBED)?,
                ffn_norm1: vector(&format!("{prefix}.ffn_norm1.weight"), EMBED)?,
                ffn_norm2: vector(&format!("{prefix}.ffn_norm2.weight"), EMBED)?,
                adaln_bias: vector(&format!("{prefix}.adaln_modulation.bias"), 4 * EMBED)?,
            });
        }
        let vectors = Vectors {
            llm_cond_norm: vector("llm_cond_norm.weight", LLM_FEATURES)?,
            input_bias: vector("input_proj.bias", EMBED)?,
            ref_bias: vector("ref_latent_proj.bias", EMBED)?,
            llm_bias: vector("llm_cond_proj.bias", EMBED)?,
            time_in_bias: vector("t_embedding.mlp_in.bias", EMBED)?,
            time_out_bias: vector("t_embedding.mlp_out.bias", EMBED)?,
            adaln_bias: vector("adaln_proj.bias", ADALN_DIM)?,
            final_adaln_bias: vector("final_layer.adaln_modulation.bias", EMBED)?,
            final_linear_bias: vector("final_layer.linear.bias", IN_CHANNELS)?,
            image_indicator: indicator("embed_image_indicator.weight")?,
            ref_indicator: indicator("reference_latent_indicator.weight")?,
            blocks,
        };
        let mut inv_freq = [0.0f32; HEAD_DIM / 2];
        for (index, value) in inv_freq.iter_mut().enumerate() {
            *value = 1.0 / (super::ROPE_THETA as f32).powf((2 * index) as f32 / HEAD_DIM as f32);
        }
        Ok(Self {
            _source: source,
            pool,
            matrices,
            vectors,
            inv_freq,
        })
    }

    pub(crate) fn session(&self) -> Result<Ideogram46Session<'_>, String> {
        let bindings = self
            .matrices
            .iter()
            .map(|(_, weight)| LinearBinding {
                weight,
                mode: LinearMode::Prepared,
            })
            .collect();
        let executor = LinearExecutor::new(
            ComputePolicy::legacy(),
            bindings,
            LINEAR_ROWS,
            self.pool.clone(),
        )
        .map_err(|error| error.to_string())?;
        let mut ids = HashMap::new();
        for (index, (name, _)) in self.matrices.iter().enumerate() {
            ids.insert(
                name.as_str(),
                executor.id(index).map_err(|e| e.to_string())?,
            );
        }
        Ok(Ideogram46Session {
            dit: self,
            executor: RefCell::new(executor),
            ids,
        })
    }

    fn time_embedding(&self, session: &Ideogram46Session<'_>, t: f32) -> Result<Vec<f32>, String> {
        let scaled = 10_000.0 * t;
        let half = EMBED / 2;
        let mut embedding = vec![0.0f32; EMBED];
        let step = 10_000.0f32.ln() / (half as f32 - 1.0);
        for index in 0..half {
            let frequency = (-(index as f32) * step).exp();
            let (sin, cos) = (scaled * frequency).sin_cos();
            embedding[index] = sin;
            embedding[half + index] = cos;
        }
        let mut hidden = session.linear_bias(
            "t_embedding.mlp_in.weight",
            &embedding,
            EMBED,
            EMBED,
            &self.vectors.time_in_bias,
        )?;
        silu_inplace(&mut hidden);
        session.linear_bias(
            "t_embedding.mlp_out.weight",
            &hidden,
            EMBED,
            EMBED,
            &self.vectors.time_out_bias,
        )
    }
}

pub(crate) struct Ideogram46Session<'a> {
    dit: &'a Ideogram46Dit,
    executor: RefCell<LinearExecutor<'a, 'static>>,
    ids: HashMap<&'a str, LinearId>,
}

impl Ideogram46Session<'_> {
    fn linear(
        &self,
        name: &str,
        input: &[f32],
        n_in: usize,
        n_out: usize,
    ) -> Result<Vec<f32>, String> {
        if n_in == 0 || n_out == 0 || input.is_empty() || input.len() % n_in != 0 {
            return Err(format!("Invalid Ideogram 4.6 projection input: {name}"));
        }
        let id = *self
            .ids
            .get(name)
            .ok_or_else(|| format!("Unbound Ideogram 4.6 projection: {name}"))?;
        let rows = input.len() / n_in;
        let mut output = vec![0.0f32; rows * n_out];
        for (input, output) in input
            .chunks(LINEAR_ROWS * n_in)
            .zip(output.chunks_mut(LINEAR_ROWS * n_out))
        {
            self.executor
                .borrow_mut()
                .run(id, input, input.len() / n_in, output)
                .map_err(|error| error.to_string())?;
        }
        require_finite(&output, name)?;
        Ok(output)
    }

    fn linear_bias(
        &self,
        name: &str,
        input: &[f32],
        n_in: usize,
        n_out: usize,
        bias: &[f32],
    ) -> Result<Vec<f32>, String> {
        if bias.len() != n_out {
            return Err(format!("Invalid Ideogram 4.6 bias for {name}"));
        }
        let mut output = self.linear(name, input, n_in, n_out)?;
        for row in output.chunks_exact_mut(n_out) {
            for (value, bias) in row.iter_mut().zip(bias) {
                *value += *bias;
            }
        }
        Ok(output)
    }

    fn add_vector(hidden: &mut [f32], vector: &[f32], offset: usize) {
        for (value, vector) in hidden.iter_mut().zip(&vector[offset..offset + EMBED]) {
            *value += *vector;
        }
    }

    fn apply_mrope(
        &self,
        values: &mut [f32],
        heads: usize,
        position: [usize; 3],
    ) -> Result<(), String> {
        if values.len() != heads * HEAD_DIM {
            return Err("Invalid Ideogram 4.6 RoPE buffer".into());
        }
        let half = HEAD_DIM / 2;
        let (cos, sin) = mrope_cos_sin(&self.dit.inv_freq, position);
        for head in values.chunks_exact_mut(HEAD_DIM) {
            for index in 0..half {
                let first = head[index];
                let second = head[half + index];
                head[index] = first * cos[index] - second * sin[index];
                head[half + index] = second * cos[half + index] + first * sin[half + index];
            }
        }
        Ok(())
    }

    pub(crate) fn predict(
        &self,
        text_features: &[f32],
        reference_features: &[f32],
        noise: &[f32],
        layout: &SequenceLayout,
        t: f32,
    ) -> Result<Vec<f32>, String> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err("Ideogram 4.6 timestep must be finite and within [0, 1]".into());
        }
        let num_refs = layout.num_refs();
        let num_images = layout.num_images();
        let seq_len = layout.len();
        if text_features.len() != layout.num_text * LLM_FEATURES
            || reference_features.len() != num_refs * REF_CHANNELS
            || noise.len() != num_images * IN_CHANNELS
        {
            return Err("Invalid Ideogram 4.6 sequence feature lengths".into());
        }
        require_finite(text_features, "Ideogram 4.6 text features")?;
        require_finite(reference_features, "Ideogram 4.6 reference features")?;
        require_finite(noise, "Ideogram 4.6 noise")?;

        let dit = self.dit;
        let mut hidden = vec![0.0f32; seq_len * EMBED];
        let text_norm = rms_norm_rows(
            text_features,
            layout.num_text,
            &dit.vectors.llm_cond_norm,
            FINAL_NORM_EPS,
        )?;
        let text_proj = self.linear_bias(
            "llm_cond_proj.weight",
            &text_norm,
            LLM_FEATURES,
            EMBED,
            &dit.vectors.llm_bias,
        )?;
        for token in 0..layout.num_text {
            let row = &mut hidden[token * EMBED..(token + 1) * EMBED];
            row.copy_from_slice(&text_proj[token * EMBED..(token + 1) * EMBED]);
            Self::add_vector(row, &dit.vectors.image_indicator, 0);
            Self::add_vector(row, &dit.vectors.ref_indicator, 0);
        }
        let ref_proj = if num_refs == 0 {
            Vec::new()
        } else {
            self.linear_bias(
                "ref_latent_proj.weight",
                reference_features,
                REF_CHANNELS,
                EMBED,
                &dit.vectors.ref_bias,
            )?
        };
        let ref_start = layout.num_text;
        for token in 0..num_refs {
            let row = &mut hidden[(ref_start + token) * EMBED..(ref_start + token + 1) * EMBED];
            row.copy_from_slice(&ref_proj[token * EMBED..(token + 1) * EMBED]);
            Self::add_vector(row, &dit.vectors.image_indicator, 0);
            Self::add_vector(row, &dit.vectors.ref_indicator, EMBED);
        }
        let image_proj = self.linear_bias(
            "input_proj.weight",
            noise,
            IN_CHANNELS,
            EMBED,
            &dit.vectors.input_bias,
        )?;
        let image_start = ref_start + num_refs;
        for token in 0..num_images {
            let row = &mut hidden[(image_start + token) * EMBED..(image_start + token + 1) * EMBED];
            row.copy_from_slice(&image_proj[token * EMBED..(token + 1) * EMBED]);
            Self::add_vector(row, &dit.vectors.image_indicator, EMBED);
            Self::add_vector(row, &dit.vectors.ref_indicator, 0);
        }

        let time = dit.time_embedding(self, t)?;
        let mut adaln_input = self.linear_bias(
            "adaln_proj.weight",
            &time,
            EMBED,
            ADALN_DIM,
            &dit.vectors.adaln_bias,
        )?;
        silu_inplace(&mut adaln_input);

        let positions = layout.positions();
        let attention_spec = AttentionSpec {
            query_tokens: seq_len,
            key_tokens: seq_len,
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: HEAD_DIM,
            causal: false,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        };

        for layer in 0..LAYERS {
            let prefix = format!("layers.{layer}");
            let block = &dit.vectors.blocks[layer];
            let modulation = self.linear_bias(
                &format!("{prefix}.adaln_modulation.weight"),
                &adaln_input,
                ADALN_DIM,
                4 * EMBED,
                &block.adaln_bias,
            )?;
            let scale_msa: Vec<f32> = modulation[..EMBED]
                .iter()
                .map(|value| 1.0 + *value)
                .collect();
            let gate_msa: Vec<f32> = modulation[EMBED..2 * EMBED]
                .iter()
                .map(|value| value.tanh())
                .collect();
            let scale_mlp: Vec<f32> = modulation[2 * EMBED..3 * EMBED]
                .iter()
                .map(|value| 1.0 + *value)
                .collect();
            let gate_mlp: Vec<f32> = modulation[3 * EMBED..4 * EMBED]
                .iter()
                .map(|value| value.tanh())
                .collect();

            let mut normed = rms_norm_rows(&hidden, seq_len, &block.attention_norm1, NORM_EPS)?;
            for row in normed.chunks_exact_mut(EMBED) {
                for (value, scale) in row.iter_mut().zip(&scale_msa) {
                    *value *= *scale;
                }
            }
            let qkv = self.linear(
                &format!("{prefix}.attention.qkv.weight"),
                &normed,
                EMBED,
                3 * EMBED,
            )?;
            let mut q = vec![0.0f32; seq_len * EMBED];
            let mut k = vec![0.0f32; seq_len * EMBED];
            let mut v = vec![0.0f32; seq_len * EMBED];
            for token in 0..seq_len {
                let source = &qkv[token * 3 * EMBED..(token + 1) * 3 * EMBED];
                q[token * EMBED..(token + 1) * EMBED].copy_from_slice(&source[..EMBED]);
                k[token * EMBED..(token + 1) * EMBED].copy_from_slice(&source[EMBED..2 * EMBED]);
                v[token * EMBED..(token + 1) * EMBED]
                    .copy_from_slice(&source[2 * EMBED..3 * EMBED]);
            }
            for token in 0..seq_len {
                let position = positions[token];
                for head in 0..HEADS {
                    let range =
                        token * EMBED + head * HEAD_DIM..token * EMBED + (head + 1) * HEAD_DIM;
                    rms_norm_inplace(&mut q[range.clone()], &block.norm_q, NORM_EPS);
                    rms_norm_inplace(&mut k[range.clone()], &block.norm_k, NORM_EPS);
                }
                self.apply_mrope(&mut q[token * EMBED..(token + 1) * EMBED], HEADS, position)?;
                self.apply_mrope(&mut k[token * EMBED..(token + 1) * EMBED], HEADS, position)?;
            }
            let attention = attention_online(&q, &k, &v, attention_spec)?;
            let attn_proj = self.linear(
                &format!("{prefix}.attention.o.weight"),
                &attention,
                EMBED,
                EMBED,
            )?;
            let attn_norm = rms_norm_rows(&attn_proj, seq_len, &block.attention_norm2, NORM_EPS)?;
            for token in 0..seq_len {
                let row = &mut hidden[token * EMBED..(token + 1) * EMBED];
                let update = &attn_norm[token * EMBED..(token + 1) * EMBED];
                for index in 0..EMBED {
                    row[index] += gate_msa[index] * update[index];
                }
            }

            let mut ffn_norm = rms_norm_rows(&hidden, seq_len, &block.ffn_norm1, NORM_EPS)?;
            for row in ffn_norm.chunks_exact_mut(EMBED) {
                for (value, scale) in row.iter_mut().zip(&scale_mlp) {
                    *value *= *scale;
                }
            }
            let gate = self.linear(
                &format!("{prefix}.feed_forward.w1.weight"),
                &ffn_norm,
                EMBED,
                FFN,
            )?;
            let up = self.linear(
                &format!("{prefix}.feed_forward.w3.weight"),
                &ffn_norm,
                EMBED,
                FFN,
            )?;
            let mut activated = gate;
            silu_inplace(&mut activated);
            for (value, up) in activated.iter_mut().zip(&up) {
                *value *= *up;
            }
            let down = self.linear(
                &format!("{prefix}.feed_forward.w2.weight"),
                &activated,
                FFN,
                EMBED,
            )?;
            let down_norm = rms_norm_rows(&down, seq_len, &block.ffn_norm2, NORM_EPS)?;
            for token in 0..seq_len {
                let row = &mut hidden[token * EMBED..(token + 1) * EMBED];
                let update = &down_norm[token * EMBED..(token + 1) * EMBED];
                for index in 0..EMBED {
                    row[index] += gate_mlp[index] * update[index];
                }
            }
        }

        let mut final_condition = adaln_input.clone();
        silu_inplace(&mut final_condition);
        let final_mod = self.linear_bias(
            "final_layer.adaln_modulation.weight",
            &final_condition,
            ADALN_DIM,
            EMBED,
            &dit.vectors.final_adaln_bias,
        )?;
        let mut output_rows = Vec::with_capacity(num_images * EMBED);
        for token in image_start..seq_len {
            let row = &hidden[token * EMBED..(token + 1) * EMBED];
            let normalized = layer_norm_no_affine(row, FINAL_NORM_EPS)?;
            for (index, value) in normalized.into_iter().enumerate() {
                output_rows.push(value * (1.0 + final_mod[index]));
            }
        }
        self.linear_bias(
            "final_layer.linear.weight",
            &output_rows,
            EMBED,
            IN_CHANNELS,
            &dit.vectors.final_linear_bias,
        )
    }
}

fn mrope_cos_sin(
    inv_freq: &[f32; HEAD_DIM / 2],
    position: [usize; 3],
) -> ([f32; HEAD_DIM], [f32; HEAD_DIM]) {
    let half = HEAD_DIM / 2;
    let mut cos = [0.0f32; HEAD_DIM];
    let mut sin = [0.0f32; HEAD_DIM];
    for index in 0..half {
        let axis = if index < super::MROPE_SECTIONS[1] * 3 && index % 3 == 1 {
            1
        } else if index < super::MROPE_SECTIONS[2] * 3 && index % 3 == 2 {
            2
        } else {
            0
        };
        let angle = inv_freq[index] * position[axis] as f32;
        let (s, c) = angle.sin_cos();
        cos[index] = c;
        sin[index] = s;
        cos[half + index] = c;
        sin[half + index] = s;
    }
    (cos, sin)
}

fn layer_norm_no_affine(input: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() || !eps.is_finite() || eps < 0.0 {
        return Err("Invalid Ideogram 4.6 final LayerNorm".into());
    }
    let mean = input.iter().map(|value| f64::from(*value)).sum::<f64>() / input.len() as f64;
    let variance = input
        .iter()
        .map(|value| {
            let centered = f64::from(*value) - mean;
            centered * centered
        })
        .sum::<f64>()
        / input.len() as f64;
    let inverse = (variance + eps as f64).sqrt().recip();
    Ok(input
        .iter()
        .map(|value| ((f64::from(*value) - mean) * inverse) as f32)
        .collect())
}

pub(crate) fn validate_dit(source: &dyn TensorSource) -> Result<(), String> {
    let arch = source
        .metadata("general.architecture")
        .and_then(|value| value.to_string_val())
        .unwrap_or_default();
    if arch != super::ARCH {
        return Err(format!(
            "Ideogram 4.6 transformer requires general.architecture={:?}, got {arch:?}",
            super::ARCH
        ));
    }
    let meta_usize = |key: &str| -> Result<usize, String> {
        source
            .metadata(&format!("{}.{key}", super::ARCH))
            .and_then(crate::core::tensor::MetaValue::to_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("Missing or invalid Ideogram 4.6 metadata: {key}"))
    };
    let meta_f32 = |key: &str| -> Result<f32, String> {
        source
            .metadata(&format!("{}.{key}", super::ARCH))
            .and_then(crate::core::tensor::MetaValue::to_f64)
            .map(|value| value as f32)
            .ok_or_else(|| format!("Missing or invalid Ideogram 4.6 metadata: {key}"))
    };
    for (key, expected) in [
        ("embedding_length", EMBED),
        ("block_count", LAYERS),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("feed_forward_length", FFN),
        ("adaln_length", ADALN_DIM),
        ("in_channels", IN_CHANNELS),
        ("ref_in_channels", REF_CHANNELS),
        ("llm_features_dim", LLM_FEATURES),
    ] {
        if meta_usize(key)? != expected {
            return Err(format!(
                "Ideogram 4.6 transformer metadata {key} must be {expected}"
            ));
        }
    }
    if meta_f32("rope.freq_base")? != super::ROPE_THETA
        || meta_f32("attention.layer_norm_rms_epsilon")? != NORM_EPS
        || meta_f32("final_norm_epsilon")? != FINAL_NORM_EPS
    {
        return Err("Ideogram 4.6 transformer rotary or normalization metadata mismatch".into());
    }
    let sections = source
        .metadata("ideogram46.rope.dimension_sections")
        .and_then(crate::core::tensor::MetaValue::to_arr)
        .ok_or("Missing Ideogram 4.6 rope.dimension_sections metadata")?;
    let parsed_sections = sections
        .iter()
        .map(crate::core::tensor::MetaValue::to_u64)
        .collect::<Option<Vec<_>>>()
        .ok_or("Invalid Ideogram 4.6 rope.dimension_sections metadata")?;
    if parsed_sections != [24, 20, 20] {
        return Err("Ideogram 4.6 rope.dimension_sections must be [24, 20, 20]".into());
    }
    let matrix_types = [
        GGMLType::BF16,
        GGMLType::F16,
        GGMLType::F32,
        GGMLType::Q8_0,
        GGMLType::Q4K,
    ];
    let vector_types = [GGMLType::BF16, GGMLType::F32];
    let require_matrix = |name: &str, n_in: usize, n_out: usize| -> Result<(), String> {
        crate::core::tensor::require_tensor_meta(
            source,
            name,
            &[n_in as u64, n_out as u64],
            &matrix_types,
        )
        .map(|_| ())?;
        crate::core::tensor::require_tensor_data(source, name)
    };
    let require_vector = |name: &str, len: usize| -> Result<(), String> {
        crate::core::tensor::require_tensor_meta(source, name, &[len as u64], &vector_types)
            .map(|_| ())?;
        crate::core::tensor::require_tensor_data(source, name)
    };
    for (name, n_in, n_out) in matrix_specs() {
        require_matrix(&name, n_in, n_out)?;
    }
    for (name, len) in [
        ("llm_cond_norm.weight", LLM_FEATURES),
        ("input_proj.bias", EMBED),
        ("ref_latent_proj.bias", EMBED),
        ("llm_cond_proj.bias", EMBED),
        ("t_embedding.mlp_in.bias", EMBED),
        ("t_embedding.mlp_out.bias", EMBED),
        ("adaln_proj.bias", ADALN_DIM),
        ("final_layer.adaln_modulation.bias", EMBED),
        ("final_layer.linear.bias", IN_CHANNELS),
    ] {
        require_vector(name, len)?;
    }
    for name in [
        "embed_image_indicator.weight",
        "reference_latent_indicator.weight",
    ] {
        crate::core::tensor::require_tensor_meta(source, name, &[EMBED as u64, 2], &vector_types)?;
        crate::core::tensor::require_tensor_data(source, name)?;
    }
    for layer in 0..LAYERS {
        let prefix = format!("layers.{layer}");
        for (suffix, len) in [
            ("attention.norm_q.weight", HEAD_DIM),
            ("attention.norm_k.weight", HEAD_DIM),
            ("attention_norm1.weight", EMBED),
            ("attention_norm2.weight", EMBED),
            ("ffn_norm1.weight", EMBED),
            ("ffn_norm2.weight", EMBED),
            ("adaln_modulation.bias", 4 * EMBED),
        ] {
            require_vector(&format!("{prefix}.{suffix}"), len)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_layout_matches_the_official_reference_and_image_positions() {
        let layout = SequenceLayout {
            num_text: 3,
            reference_grids: vec![(2, 3), (1, 2)],
            grid_h: 2,
            grid_w: 2,
        };
        let positions = layout.positions();
        assert_eq!(positions.len(), layout.len());
        assert_eq!(&positions[..3], &[[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(
            &positions[3..9],
            &[
                [3, 3, 3],
                [3, 3, 4],
                [3, 3, 5],
                [3, 4, 3],
                [3, 4, 4],
                [3, 4, 5],
            ]
        );
        assert_eq!(&positions[9..11], &[[7, 7, 7], [7, 7, 8]]);
        assert_eq!(
            &positions[11..],
            &[
                [65536, 65536, 65536],
                [65536, 65536, 65537],
                [65536, 65537, 65536],
                [65536, 65537, 65537],
            ]
        );
    }

    #[test]
    fn mrope_interleaves_the_height_and_width_axes_exactly_where_the_sections_say() {
        let mut inv_freq = [0.0f32; HEAD_DIM / 2];
        for (index, value) in inv_freq.iter_mut().enumerate() {
            *value = index as f32 + 1.0;
        }
        let position = [2usize, 3, 5];
        let (cos, sin) = mrope_cos_sin(&inv_freq, position);
        for (index, axis_position) in [(0, 2.0), (1, 3.0), (2, 5.0), (59, 5.0), (61, 2.0)] {
            let angle = inv_freq[index] * axis_position;
            assert!((cos[index] - angle.cos()).abs() < 1e-6);
            assert!((sin[index] - angle.sin()).abs() < 1e-6);
            assert_eq!(cos[index + HEAD_DIM / 2], cos[index]);
            assert_eq!(sin[index + HEAD_DIM / 2], sin[index]);
        }
    }

    #[test]
    fn matrix_inventory_covers_the_released_dit_projections() {
        let specs = matrix_specs();
        assert_eq!(specs.len(), 212);
        assert!(specs.contains(&("layers.0.attention.qkv.weight".into(), EMBED, 3 * EMBED)));
        assert!(specs.contains(&("final_layer.linear.weight".into(), EMBED, IN_CHANNELS)));
    }
}
