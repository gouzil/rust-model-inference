use super::{LATENT_SCALE, LATENT_SHIFT, REFERENCE_PATCH, VAE_CHANNELS};
use crate::core::tensor::{require_tensor_data, require_tensor_meta, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::z_image::vae::FluxVae;
use crate::models::diffusion::DiffusionRgb;
use std::sync::Arc;

pub(crate) struct Ideogram46Vae {
    inner: FluxVae,
}

impl Ideogram46Vae {
    pub(crate) fn load(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        validate_vae_source(source.as_ref())?;
        let inner = FluxVae::load_flux2_autoencoder(source, pool)?;
        Ok(Self { inner })
    }

    pub(crate) fn encode_reference(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize, usize), String> {
        if width == 0 || height == 0 || width % 32 != 0 || height % 32 != 0 {
            return Err("Ideogram 4.6 reference sides must be positive multiples of 32".into());
        }
        let mean = self.inner.encode_flux2_mean_wh(rgb, width, height)?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "ideogram46.vae.mean",
            None,
            &[VAE_CHANNELS, height / 8, width / 8],
            &mean,
        ));
        pack_reference_latents(&mean, width, height)
    }

    pub(crate) fn decode_tokens(
        &self,
        tokens: &[f32],
        grid_w: usize,
        grid_h: usize,
    ) -> Result<DiffusionRgb, String> {
        let (planar, latent_w, latent_h) = unpack_output_tokens(tokens, grid_w, grid_h)?;
        self.inner.decode_mapped_rgb_wh(&planar, latent_w, latent_h)
    }
}

pub(crate) fn pack_reference_latents(
    mean: &[f32],
    width: usize,
    height: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let latent_w = width / 8;
    let latent_h = height / 8;
    let grid_w = latent_w / REFERENCE_PATCH;
    let grid_h = latent_h / REFERENCE_PATCH;
    let latent_spatial = latent_w
        .checked_mul(latent_h)
        .ok_or("Ideogram 4.6 reference latent size overflow")?;
    if mean.len() != VAE_CHANNELS * latent_spatial {
        return Err("Invalid Ideogram 4.6 reference encoder output".into());
    }
    let tokens = grid_h
        .checked_mul(grid_w)
        .and_then(|count| count.checked_mul(REFERENCE_PATCH * REFERENCE_PATCH * VAE_CHANNELS))
        .ok_or("Ideogram 4.6 reference token count overflow")?;
    let mut packed = vec![0.0f32; tokens];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let token = gy * grid_w + gx;
            for dy in 0..REFERENCE_PATCH {
                for dx in 0..REFERENCE_PATCH {
                    let y = gy * REFERENCE_PATCH + dy;
                    let x = gx * REFERENCE_PATCH + dx;
                    let slot = ((y & 1) * 2 + (x & 1)) * VAE_CHANNELS;
                    for channel in 0..VAE_CHANNELS {
                        let value = mean[channel * latent_spatial + y * latent_w + x];
                        let index =
                            (token * REFERENCE_PATCH * REFERENCE_PATCH + dy * REFERENCE_PATCH + dx)
                                * VAE_CHANNELS
                                + channel;
                        packed[index] =
                            (value - LATENT_SHIFT[slot + channel]) / LATENT_SCALE[slot + channel];
                    }
                }
            }
        }
    }
    if packed.iter().any(|value| !value.is_finite()) {
        return Err("Non-finite Ideogram 4.6 reference latent".into());
    }
    Ok((packed, grid_w, grid_h))
}

pub(crate) fn unpack_output_tokens(
    tokens: &[f32],
    grid_w: usize,
    grid_h: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let latent_w = grid_w
        .checked_mul(2)
        .ok_or("Ideogram 4.6 output latent width overflow")?;
    let latent_h = grid_h
        .checked_mul(2)
        .ok_or("Ideogram 4.6 output latent height overflow")?;
    let latent_spatial = latent_w
        .checked_mul(latent_h)
        .ok_or("Ideogram 4.6 output latent size overflow")?;
    let expected_tokens = grid_w
        .checked_mul(grid_h)
        .and_then(|count| count.checked_mul(4 * VAE_CHANNELS))
        .ok_or("Ideogram 4.6 output token count overflow")?;
    if tokens.len() != expected_tokens {
        return Err(format!(
            "Invalid Ideogram 4.6 output latent token count: expected {expected_tokens}, got {}",
            tokens.len()
        ));
    }
    let mut planar = vec![0.0f32; VAE_CHANNELS * latent_spatial];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let token = gy * grid_w + gx;
            for dy in 0..2 {
                for dx in 0..2 {
                    for channel in 0..VAE_CHANNELS {
                        let slot = (dy * 2 + dx) * VAE_CHANNELS + channel;
                        let value = tokens[(token * 4 + dy * 2 + dx) * VAE_CHANNELS + channel]
                            * LATENT_SCALE[slot]
                            + LATENT_SHIFT[slot];
                        let y = gy * 2 + dy;
                        let x = gx * 2 + dx;
                        planar[channel * latent_spatial + y * latent_w + x] = value;
                    }
                }
            }
        }
    }
    Ok((planar, latent_w, latent_h))
}

fn validate_conv(
    source: &dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
    kernel: usize,
) -> Result<(), String> {
    let weight = format!("{name}.weight");
    require_tensor_meta(
        source,
        &weight,
        &[kernel as u64, kernel as u64, input as u64, output as u64],
        &[GGMLType::F16],
    )?;
    require_tensor_data(source, &weight)?;
    let bias = format!("{name}.bias");
    require_tensor_meta(source, &bias, &[output as u64], &[GGMLType::F32])?;
    require_tensor_data(source, &bias)
}

fn validate_norm(source: &dyn TensorSource, name: &str, channels: usize) -> Result<(), String> {
    for suffix in ["weight", "bias"] {
        let tensor = format!("{name}.{suffix}");
        require_tensor_meta(source, &tensor, &[channels as u64], &[GGMLType::F32])?;
        require_tensor_data(source, &tensor)?;
    }
    Ok(())
}

fn validate_block(
    source: &dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<(), String> {
    validate_norm(source, &format!("{name}.norm1"), input)?;
    validate_conv(source, &format!("{name}.conv1"), input, output, 3)?;
    validate_norm(source, &format!("{name}.norm2"), output)?;
    validate_conv(source, &format!("{name}.conv2"), output, output, 3)?;
    if input != output {
        validate_conv(source, &format!("{name}.nin_shortcut"), input, output, 1)?;
    }
    Ok(())
}

pub(crate) fn validate_vae_source(source: &dyn TensorSource) -> Result<(), String> {
    let arch = source
        .metadata("general.architecture")
        .and_then(crate::core::tensor::MetaValue::to_string_val)
        .unwrap_or_default();
    if arch != super::VAE_ARCH {
        return Err(format!(
            "Ideogram 4.6 requires its {} VAE, got architecture {arch:?}",
            super::VAE_ARCH
        ));
    }
    for name in ["bn.running_mean", "bn.running_var"] {
        require_tensor_meta(source, name, &[128], &[GGMLType::F32])?;
        require_tensor_data(source, name)?;
    }
    validate_conv(source, "encoder.quant_conv", 64, 64, 1)?;
    validate_conv(source, "post_quant_conv", 32, 32, 1)?;
    for (mode, input, first, last, output) in
        [("encoder", 3, 128, 512, 64), ("decoder", 32, 512, 128, 3)]
    {
        validate_conv(source, &format!("{mode}.conv_in"), input, first, 3)?;
        for index in [1, 2] {
            validate_block(source, &format!("{mode}.mid.block_{index}"), 512, 512)?;
        }
        validate_norm(source, &format!("{mode}.mid.attn_1.norm"), 512)?;
        for name in ["q", "k", "v", "proj_out"] {
            validate_conv(source, &format!("{mode}.mid.attn_1.{name}"), 512, 512, 1)?;
        }
        validate_norm(source, &format!("{mode}.norm_out"), last)?;
        validate_conv(source, &format!("{mode}.conv_out"), last, output, 3)?;
    }
    for (stage, input, output) in [(0, 128, 128), (1, 128, 256), (2, 256, 512), (3, 512, 512)] {
        for index in 0..2 {
            validate_block(
                source,
                &format!("encoder.down.{stage}.block.{index}"),
                if index == 0 { input } else { output },
                output,
            )?;
        }
        if stage != 3 {
            validate_conv(
                source,
                &format!("encoder.down.{stage}.downsample.conv"),
                output,
                output,
                3,
            )?;
        }
    }
    for (stage, input, output) in [(3, 512, 512), (2, 512, 512), (1, 512, 256), (0, 256, 128)] {
        for index in 0..3 {
            validate_block(
                source,
                &format!("decoder.up.{stage}.block.{index}"),
                if index == 0 { input } else { output },
                output,
            )?;
        }
        if stage != 0 {
            validate_conv(
                source,
                &format!("decoder.up.{stage}.upsample.conv"),
                output,
                output,
                3,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo};

    struct MetadataOnly(Option<MetaValue>);
    impl TensorSource for MetadataOnly {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture")
                .then_some(self.0.as_ref())
                .flatten()
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn vae_contract_rejects_wrong_architecture() {
        let error = validate_vae_source(&MetadataOnly(Some(MetaValue::String("flux3_vae".into()))))
            .unwrap_err();
        assert!(error.contains("ideogram46_vae"), "{error}");
    }

    #[test]
    fn reference_patch_packing_uses_the_official_slot_and_channel_order() {
        let width = 64;
        let height = 64;
        let latent_w = width / 8;
        let latent_h = height / 8;
        let mut mean = vec![0.0f32; VAE_CHANNELS * latent_w * latent_h];
        for channel in 0..VAE_CHANNELS {
            for y in 0..latent_h {
                for x in 0..latent_w {
                    mean[channel * latent_w * latent_h + y * latent_w + x] =
                        channel as f32 + y as f32 * 10.0 + x as f32 * 0.1;
                }
            }
        }
        let (packed, grid_w, grid_h) = pack_reference_latents(&mean, width, height).unwrap();
        assert_eq!((grid_w, grid_h), (2, 2));
        assert_eq!(
            packed.len(),
            4 * REFERENCE_PATCH * REFERENCE_PATCH * VAE_CHANNELS
        );
        let gy = 1;
        let gx = 0;
        let dy = 3;
        let dx = 2;
        let channel = 17;
        let y = gy * REFERENCE_PATCH + dy;
        let x = gx * REFERENCE_PATCH + dx;
        let slot = ((y & 1) * 2 + (x & 1)) * VAE_CHANNELS + channel;
        let raw = mean[channel * latent_w * latent_h + y * latent_w + x];
        let token = gy * grid_w + gx;
        let index = (token * REFERENCE_PATCH * REFERENCE_PATCH + dy * REFERENCE_PATCH + dx)
            * VAE_CHANNELS
            + channel;
        let expected = (raw - LATENT_SHIFT[slot]) / LATENT_SCALE[slot];
        assert!((packed[index] - expected).abs() < 1e-6);
    }

    #[test]
    fn output_unpacking_uses_two_by_two_patches_and_planar_channels() {
        let grid_w = 2;
        let grid_h = 1;
        let tokens: Vec<f32> = (0..grid_w * grid_h * 128)
            .map(|index| index as f32 * 0.001)
            .collect();
        let (planar, latent_w, latent_h) = unpack_output_tokens(&tokens, grid_w, grid_h).unwrap();
        assert_eq!((latent_w, latent_h), (4, 2));
        assert_eq!(planar.len(), VAE_CHANNELS * 4 * 2);
        let gy = 0;
        let gx = 1;
        let dy = 1;
        let dx = 0;
        let channel = 7;
        let slot = (dy * 2 + dx) * VAE_CHANNELS + channel;
        let token = gy * grid_w + gx;
        let token_index = (token * 4 + dy * 2 + dx) * VAE_CHANNELS + channel;
        let expected = tokens[token_index] * LATENT_SCALE[slot] + LATENT_SHIFT[slot];
        let y = gy * 2 + dy;
        let x = gx * 2 + dx;
        assert!((planar[channel * latent_w * latent_h + y * latent_w + x] - expected).abs() < 1e-6);
    }
}
