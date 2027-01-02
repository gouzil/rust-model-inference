//! Ideogram 4.6 dev: single-stream flow-matching image generation and editing.
//!
//! The released model is a 34-layer single-stream DiT conditioned on 13
//! Qwen3-VL hidden layers, optional 4x4-patch reference latents, and 2x2-patch
//! output latents. Sampling is CFG-free Euler flow matching on a
//! resolution-aware logit-normal schedule.

mod dit;
mod text;
mod vae;

use crate::core::rng::TorchMt19937;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::{DiffusionPipeline, DiffusionRgb};
use std::sync::Arc;

pub const ARCH: &str = "ideogram46";
pub(crate) const VAE_ARCH: &str = "ideogram46_vae";

pub(crate) const EMBED: usize = 4608;
pub(crate) const LAYERS: usize = 34;
pub(crate) const HEADS: usize = 18;
pub(crate) const HEAD_DIM: usize = 256;
pub(crate) const FFN: usize = 12288;
pub(crate) const ADALN_DIM: usize = 512;
pub(crate) const IN_CHANNELS: usize = 128;
pub(crate) const REF_CHANNELS: usize = 512;
pub(crate) const LLM_FEATURES: usize = 4096 * 13;
pub(crate) const NORM_EPS: f32 = 1e-5;
pub(crate) const FINAL_NORM_EPS: f32 = 1e-6;
pub(crate) const ROPE_THETA: f32 = 5_000_000.0;
pub(crate) const MROPE_SECTIONS: [usize; 3] = [24, 20, 20];
pub(crate) const IMAGE_POSITION_OFFSET: usize = 65_536;

pub(crate) const TEXT_HIDDEN: usize = 4096;
pub(crate) const TEXT_LAYERS: usize = 36;
pub(crate) const TEXT_HEADS: usize = 32;
pub(crate) const TEXT_KV_HEADS: usize = 8;
pub(crate) const TEXT_HEAD_DIM: usize = 128;
pub(crate) const TEXT_FFN: usize = 12288;
pub(crate) const TEXT_VOCAB: usize = 151936;
pub(crate) const TEXT_TAPS: [usize; 13] = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36];

pub(crate) const MAX_TEXT_TOKENS: usize = 2048;
pub(crate) const MAX_REFERENCE_TOKENS: usize = 20_480;
pub(crate) const MIN_IMAGE_SIDE: usize = 256;
pub(crate) const MAX_IMAGE_SIDE: usize = 8192;
pub(crate) const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
pub(crate) const MAX_ASPECT_RATIO: f64 = 6.0;
pub(crate) const PATCH_SIZE: usize = 2;
pub(crate) const REFERENCE_PATCH: usize = 4;
pub(crate) const AE_SCALE: usize = 8;
pub(crate) const VAE_CHANNELS: usize = 32;

const DEFAULT_STEPS: usize = 12;
const SCHEDULE_MU: f64 = 1.25;
const SCHEDULE_STD: f64 = 2.25;
const SCHEDULE_ALPHA: f64 = 0.25;
const SCHEDULE_KNOWN_PIXELS: f64 = 512.0 * 512.0;
const LOGSNR_MIN: f64 = -15.0;
const LOGSNR_MAX: f64 = 18.0;

pub(crate) const LATENT_SHIFT: [f32; 128] = [
    0.01984364,
    0.10149707,
    0.29689495,
    0.27188619,
    -0.21445648,
    -0.15979549,
    0.05021099,
    -0.15083604,
    -0.15360136,
    -0.20131799,
    0.01922352,
    0.06226260,
    0.10140969,
    -0.06739428,
    0.37582610,
    -0.23371200,
    0.35164491,
    -0.02590912,
    -0.02719350,
    -0.10833897,
    -0.14768480,
    -0.01130957,
    -0.22983720,
    0.23526423,
    -0.10893522,
    0.11957631,
    0.04047799,
    0.31345890,
    -0.17225064,
    -0.18646109,
    -0.34691978,
    -0.03571246,
    0.02583857,
    0.10190072,
    0.28402294,
    0.26952152,
    -0.21634675,
    -0.17938656,
    0.04358909,
    -0.15007621,
    -0.15485020,
    -0.18971131,
    0.02710861,
    0.05609494,
    0.10697846,
    -0.06854968,
    0.38167698,
    -0.24269937,
    0.35705471,
    -0.03063305,
    -0.02946109,
    -0.11244286,
    -0.14336038,
    -0.01362137,
    -0.21863696,
    0.23228983,
    -0.11739769,
    0.11693044,
    0.02563311,
    0.31356594,
    -0.17420591,
    -0.19006285,
    -0.34905377,
    -0.04025005,
    0.01924137,
    0.07652984,
    0.29956080,
    0.26280570,
    -0.22011674,
    -0.12715361,
    0.04879879,
    -0.14075719,
    -0.15935895,
    -0.21235840,
    0.01974813,
    0.05523547,
    0.10011992,
    -0.06428964,
    0.37781868,
    -0.21491644,
    0.34254215,
    -0.03153528,
    -0.03100820,
    -0.10761415,
    -0.14730405,
    -0.02475182,
    -0.22855880,
    0.25150810,
    -0.10445128,
    0.12446000,
    0.07062869,
    0.30880162,
    -0.18016875,
    -0.18869164,
    -0.34533499,
    -0.01291770,
    0.02578168,
    0.07993659,
    0.28642181,
    0.26038408,
    -0.22459419,
    -0.14820155,
    0.04059549,
    -0.14043529,
    -0.16111187,
    -0.20203050,
    0.02602069,
    0.04852717,
    0.10432153,
    -0.06309942,
    0.38402443,
    -0.22397003,
    0.34814481,
    -0.03774432,
    -0.03381438,
    -0.11245691,
    -0.14128767,
    -0.02853208,
    -0.21752016,
    0.24872463,
    -0.11399775,
    0.12226870,
    0.05620835,
    0.30917800,
    -0.18065738,
    -0.19401479,
    -0.34495114,
    -0.01760592,
];

pub(crate) const LATENT_SCALE: [f32; 128] = [
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.66753160, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.79192650,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.54085310, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.55843750, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.64636210, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.67673140, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.57309060, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
];

#[derive(Debug, Clone)]
pub struct ReferenceImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl ReferenceImage {
    pub fn from_rgb_image(image: &image::RgbImage) -> Self {
        Self {
            width: image.width() as usize,
            height: image.height() as usize,
            rgb: image.as_raw().clone(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or("Ideogram 4.6 reference image size overflow")?;
        if self.width == 0
            || self.height == 0
            || self.rgb.len() != expected
            || self.width > u32::MAX as usize
            || self.height > u32::MAX as usize
        {
            return Err("Invalid Ideogram 4.6 reference RGB image".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Ideogram46Options {
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub steps: usize,
    pub seed: u64,
    pub references: Vec<ReferenceImage>,
}

impl Default for Ideogram46Options {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            steps: DEFAULT_STEPS,
            seed: 0,
            references: Vec::new(),
        }
    }
}

impl Ideogram46Options {
    pub(crate) fn validate(&self) -> Result<(), String> {
        resolve_dimensions(self).map(|_| ())
    }
}

pub struct Ideogram46Pipeline {
    dit: dit::Ideogram46Dit,
    text: text::Ideogram46TextEncoder,
    vae: vae::Ideogram46Vae,
}

impl Ideogram46Pipeline {
    pub fn load(
        diffusion: Arc<dyn TensorSource>,
        text: Arc<dyn TensorSource>,
        vae: Arc<dyn TensorSource>,
        n_threads: usize,
    ) -> Result<Self, String> {
        if n_threads == 0 {
            return Err("Ideogram 4.6 requires a positive thread count".into());
        }
        dit::validate_dit(diffusion.as_ref())?;
        text::validate_text_source(text.as_ref())?;
        vae::validate_vae_source(vae.as_ref())?;
        let pool = Arc::new(ComputePool::new(n_threads));
        Ok(Self {
            dit: dit::Ideogram46Dit::load(diffusion, Arc::clone(&pool))?,
            text: text::Ideogram46TextEncoder::load(text, Arc::clone(&pool))?,
            vae: vae::Ideogram46Vae::load(vae, pool)?,
        })
    }

    pub fn generate(
        &self,
        prompt: &str,
        options: &Ideogram46Options,
    ) -> Result<DiffusionRgb, String> {
        if options.steps == 0 || options.steps > 1000 {
            return Err("Ideogram 4.6 steps must be in 1..=1000".into());
        }
        if prompt.trim().is_empty() {
            return Err("Ideogram 4.6 prompt must not be empty".into());
        }
        let (width, height, final_size) = resolve_dimensions(options)?;
        let has_references = !options.references.is_empty();
        let ids = self.text.tokenize(prompt, has_references)?;
        let num_text = ids.len();

        let mut reference_features = Vec::new();
        let mut reference_grids = Vec::with_capacity(options.references.len());
        for (_index, reference) in options.references.iter().enumerate() {
            let (snapped_w, snapped_h) = snap_reference_size(reference.width, reference.height)?;
            let rgb = resize_rgb(
                &reference.rgb,
                reference.width,
                reference.height,
                snapped_w,
                snapped_h,
            )?;
            let (tokens, grid_w, grid_h) = self.vae.encode_reference(&rgb, snapped_w, snapped_h)?;
            #[cfg(feature = "parity-trace")]
            {
                crate::parity_trace::report(crate::parity_trace::checkpoint(
                    &format!("ideogram46.reference.{_index}"),
                    None,
                    &[grid_h * grid_w, REF_CHANNELS],
                    &tokens,
                ));
            }
            reference_features.extend(tokens);
            reference_grids.push((grid_h, grid_w));
        }

        let text_features = self.text.encode_ids(&ids)?;
        let layout = dit::SequenceLayout {
            num_text,
            reference_grids,
            grid_h: height / (PATCH_SIZE * AE_SCALE),
            grid_w: width / (PATCH_SIZE * AE_SCALE),
        };
        let num_images = layout.num_images();
        let mut latent = vec![0.0f32; num_images * IN_CHANNELS];
        TorchMt19937::new(options.seed).fill_normal(&mut latent);
        #[cfg(feature = "parity-trace")]
        {
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "ideogram46.noise",
                None,
                &[num_images, IN_CHANNELS],
                &latent,
            ));
        }

        let schedule = ResolutionSchedule::new(width, height);
        let intervals = step_intervals(options.steps);
        let session = self.dit.session()?;
        for step in (0..options.steps).rev() {
            let t = schedule.at(intervals[step + 1])?;
            let s = schedule.at(intervals[step])?;
            let velocity =
                session.predict(&text_features, &reference_features, &latent, &layout, t)?;
            #[cfg(feature = "parity-trace")]
            {
                crate::parity_trace::report(crate::parity_trace::checkpoint(
                    &format!("ideogram46.velocity.{}", options.steps - 1 - step),
                    None,
                    &[num_images, IN_CHANNELS],
                    &velocity,
                ));
            }
            let delta = s - t;
            for (value, velocity) in latent.iter_mut().zip(velocity) {
                *value += velocity * delta;
            }
            #[cfg(feature = "parity-trace")]
            {
                crate::parity_trace::report(crate::parity_trace::checkpoint(
                    &format!("ideogram46.latent.{}", options.steps - 1 - step),
                    None,
                    &[num_images, IN_CHANNELS],
                    &latent,
                ));
            }
            eprintln!(
                "[ideogram46] denoise {}/{}",
                options.steps - step,
                options.steps
            );
        }

        let decoded = self
            .vae
            .decode_tokens(&latent, layout.grid_w, layout.grid_h)?;
        if let Some((target_w, target_h)) = final_size {
            if decoded.width as usize != target_w || decoded.height as usize != target_h {
                return Ok(DiffusionRgb {
                    width: u32::try_from(target_w)
                        .map_err(|_| "Ideogram 4.6 output width does not fit u32")?,
                    height: u32::try_from(target_h)
                        .map_err(|_| "Ideogram 4.6 output height does not fit u32")?,
                    bytes: resize_rgb(
                        &decoded.bytes,
                        decoded.width as usize,
                        decoded.height as usize,
                        target_w,
                        target_h,
                    )?,
                });
            }
        }
        Ok(decoded)
    }
}

impl DiffusionPipeline for Ideogram46Pipeline {
    type Options = Ideogram46Options;

    fn load(
        diffusion: Arc<dyn TensorSource>,
        text: Arc<dyn TensorSource>,
        vae: Arc<dyn TensorSource>,
        n_threads: usize,
    ) -> Result<Self, String> {
        Self::load(diffusion, text, vae, n_threads)
    }

    fn generate_rgb(
        &self,
        prompt: &str,
        options: &Ideogram46Options,
    ) -> Result<DiffusionRgb, String> {
        self.generate(prompt, options)
    }
}

pub(crate) fn matches_signature(source: &dyn TensorSource) -> bool {
    let arch = source
        .metadata("general.architecture")
        .and_then(crate::core::tensor::MetaValue::to_string_val)
        .unwrap_or_default();
    arch == ARCH
        || (arch.is_empty()
            && source.tensor_info("llm_cond_proj.weight").is_some()
            && source
                .tensor_info("layers.0.attention.qkv.weight")
                .is_some())
}

fn check_image_size(width: usize, height: usize, name: &str) -> Result<(), String> {
    let area = width
        .checked_mul(height)
        .ok_or_else(|| format!("Ideogram 4.6 {name} size overflow"))?;
    let max_side = width.max(height);
    let min_side = width.min(height);
    if width == 0
        || height == 0
        || min_side < MIN_IMAGE_SIDE
        || max_side > MAX_IMAGE_SIDE
        || area > MAX_IMAGE_PIXELS
        || max_side as f64 > MAX_ASPECT_RATIO * min_side as f64
    {
        return Err(format!(
            "Ideogram 4.6 {name} is {width}x{height}, outside the supported sizes: \
             each side {MIN_IMAGE_SIDE}..={MAX_IMAGE_SIDE}, at most {MAX_IMAGE_PIXELS} pixels, \
             aspect ratio at most {MAX_ASPECT_RATIO}:1"
        ));
    }
    Ok(())
}

pub(crate) fn snap_reference_size(width: usize, height: usize) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("Ideogram 4.6 reference dimensions must be positive".into());
    }
    let pixels_per_side = AE_SCALE * REFERENCE_PATCH;
    let area = width as f64 * height as f64;
    let scale = (MAX_IMAGE_PIXELS as f64 / area).sqrt().min(1.0);
    let snap = |side: usize| -> Result<usize, String> {
        let scaled = (side as f64 * scale) as usize;
        scaled
            .checked_div(pixels_per_side)
            .and_then(|blocks| blocks.checked_mul(pixels_per_side))
            .map(|value| value.max(pixels_per_side))
            .ok_or_else(|| "Ideogram 4.6 reference size overflow".into())
    };
    Ok((snap(width)?, snap(height)?))
}

fn resolve_dimensions(
    options: &Ideogram46Options,
) -> Result<(usize, usize, Option<(usize, usize)>), String> {
    if options.width.is_some() != options.height.is_some() {
        return Err("Ideogram 4.6 requires both width and height, or neither".into());
    }
    let mut snapped_references = Vec::with_capacity(options.references.len());
    for (index, reference) in options.references.iter().enumerate() {
        reference.validate()?;
        let (width, height) = snap_reference_size(reference.width, reference.height)?;
        check_image_size(width, height, &format!("reference image {index}"))?;
        snapped_references.push((width, height));
    }
    let total_reference_tokens = snapped_references.iter().try_fold(0usize, |sum, &(w, h)| {
        let tokens = (w / 32)
            .checked_mul(h / 32)
            .ok_or_else(|| "Ideogram 4.6 reference token count overflow".to_string())?;
        sum.checked_add(tokens)
            .ok_or_else(|| "Ideogram 4.6 reference token budget overflow".to_string())
    })?;
    if total_reference_tokens > MAX_REFERENCE_TOKENS {
        return Err(format!(
            "Ideogram 4.6 references need {total_reference_tokens} tokens, exceeding \
             max_reference_tokens={MAX_REFERENCE_TOKENS}"
        ));
    }
    let (width, height, final_size) = match (options.width, options.height) {
        (Some(width), Some(height)) => (width, height, None),
        (None, None) => {
            let first = options
                .references
                .first()
                .ok_or("Ideogram 4.6 width and height are required without reference images")?;
            let (width, height) = snapped_references[0];
            (width, height, Some((first.width, first.height)))
        }
        _ => unreachable!(),
    };
    if width % 16 != 0 || height % 16 != 0 {
        return Err(format!(
            "Ideogram 4.6 output height and width must be multiples of 16; got {width}x{height}"
        ));
    }
    check_image_size(width, height, "the output image")?;
    Ok((width, height, final_size))
}

fn resize_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    target_width: usize,
    target_height: usize,
) -> Result<Vec<u8>, String> {
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or("Ideogram 4.6 RGB size overflow")?;
    if rgb.len() != expected {
        return Err("Invalid Ideogram 4.6 RGB buffer length".into());
    }
    if width == target_width && height == target_height {
        return Ok(rgb.to_vec());
    }
    let image = image::RgbImage::from_raw(
        u32::try_from(width).map_err(|_| "Ideogram 4.6 image width does not fit u32")?,
        u32::try_from(height).map_err(|_| "Ideogram 4.6 image height does not fit u32")?,
        rgb.to_vec(),
    )
    .ok_or("Invalid Ideogram 4.6 RGB image")?;
    let resized = image::imageops::resize(
        &image,
        u32::try_from(target_width).map_err(|_| "Ideogram 4.6 target width does not fit u32")?,
        u32::try_from(target_height).map_err(|_| "Ideogram 4.6 target height does not fit u32")?,
        image::imageops::FilterType::CatmullRom,
    );
    Ok(resized.into_raw())
}

struct ResolutionSchedule {
    mean: f64,
    std: f64,
}

impl ResolutionSchedule {
    fn new(width: usize, height: usize) -> Self {
        let pixels = width as f64 * height as f64;
        Self {
            mean: SCHEDULE_MU + SCHEDULE_ALPHA * (pixels / SCHEDULE_KNOWN_PIXELS).ln(),
            std: SCHEDULE_STD,
        }
    }

    fn at(&self, t: f32) -> Result<f32, String> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err("Ideogram 4.6 schedule input must be in [0, 1]".into());
        }
        let z = normal_quantile(t as f64);
        let y = self.mean + self.std * z;
        let sigmoid_neg = if y.is_infinite() {
            if y.is_sign_positive() {
                0.0
            } else {
                1.0
            }
        } else if y >= 0.0 {
            1.0 / (1.0 + y.exp())
        } else {
            let exp = (-y).exp();
            exp / (1.0 + exp)
        };
        let t_min = 1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp());
        let t_max = 1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp());
        Ok(sigmoid_neg.clamp(t_min, t_max) as f32)
    }
}

fn step_intervals(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|index| index as f32 / steps as f32)
        .collect()
}

fn normal_quantile(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_snapping_matches_the_official_floor_grid() {
        assert_eq!(snap_reference_size(1000, 750).unwrap(), (992, 736));
        assert_eq!(snap_reference_size(4096, 4096).unwrap(), (4096, 4096));
        assert_eq!(snap_reference_size(16384, 16384).unwrap(), (4096, 4096));
        assert_eq!(snap_reference_size(300, 200).unwrap(), (288, 192));
    }

    #[test]
    fn size_contract_matches_the_official_limits() {
        assert!(check_image_size(1024, 1024, "x").is_ok());
        assert!(check_image_size(4096, 4096, "x").is_ok());
        assert!(check_image_size(255, 1024, "x").is_err());
        assert!(check_image_size(8192, 1024, "x").is_err());
        assert!(check_image_size(256, 256, "x").is_ok());
        assert!(check_image_size(256, 1537, "x").is_err());
    }

    #[test]
    fn schedule_is_the_resolution_aware_logit_normal_curve() {
        let schedule = ResolutionSchedule::new(1024, 1024);
        let mid = schedule.at(0.5).unwrap();
        let expected = 1.0 / (1.0 + (1.25 + 0.25 * 4.0_f64.ln()).exp());
        assert!((mid as f64 - expected).abs() < 1e-6, "{mid} vs {expected}");
        let start = schedule.at(0.0).unwrap();
        let end = schedule.at(1.0).unwrap();
        assert!(start > end);
        assert!((start - 1.0 / (1.0 + (-7.5_f64).exp()) as f32).abs() < 1e-5);
        assert!((end - 1.0 / (1.0 + 9.0_f64.exp()) as f32).abs() < 1e-7);
    }

    #[test]
    fn normal_quantile_matches_known_points() {
        assert!(normal_quantile(0.0).is_infinite());
        assert!(normal_quantile(1.0).is_infinite());
        assert!(normal_quantile(0.5).abs() < 1e-12);
        assert!((normal_quantile(0.975) - 1.95996398454).abs() < 1e-8);
        assert!((normal_quantile(0.025) + 1.95996398454).abs() < 1e-8);
    }

    #[test]
    fn options_require_both_dimensions_or_a_reference() {
        let mut options = Ideogram46Options::default();
        assert!(options.validate().is_err());
        options.width = Some(256);
        assert!(options.validate().is_err());
        options.height = Some(256);
        assert!(options.validate().is_ok());
        options.references.push(ReferenceImage {
            width: 1000,
            height: 750,
            rgb: vec![0; 1000 * 750 * 3],
        });
        options.width = None;
        options.height = None;
        assert_eq!(
            resolve_dimensions(&options).unwrap(),
            (992, 736, Some((1000, 750)))
        );
    }
}
