//! Image-generation HTTP transport for the diffusion models.
//!
//! The HTTP path and CLI share the model pipelines. Z-Image and ERNIE-Image
//! produce RGB images from three components. Tessera produces an RGBA sprite
//! from a single GGUF.
//!
//! Only the models whose pipeline is a plain text-to-image one are here.
//! LongCat-Image-Edit edits a given image and Qwen-Image-2.1 drives its
//! own latent/context orchestration, so neither has a text-to-image request
//! to answer yet; their entries in `docs/MODEL_LIST.md` say so.

use super::image_generation::Request;
use crate::{
    app::CliOptions,
    compute::ComputePolicy,
    core::tensor::TensorSource,
    format::ggufrs::{open_model_source, ComponentRole},
    models::diffusion::{
        ernie_image::{ErnieImageOptions, ErnieImagePipeline},
        ideogram46::{Ideogram46Options, Ideogram46Pipeline},
        z_image::{ZImageOptions, ZImagePipeline},
        DiffusionPipeline,
    },
    models::tessera,
};
use std::sync::Arc;

/// Which of the served diffusion models a DiT GGUF is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DiffusionKind {
    ZImage,
    Ernie,
    Ideogram46,
    Tessera,
}

/// The diffusion models the image-generation route serves.
pub(super) enum DiffusionBackend {
    Tessera {
        pipeline: tessera::Pipeline,
        defaults: tessera::Options,
    },
    ZImage {
        pipeline: ZImagePipeline,
        defaults: ZImageOptions,
    },
    Ernie {
        pipeline: ErnieImagePipeline,
        defaults: ErnieImageOptions,
        /// Whether the DiT's main stack is stored in the K-quant family.
        k_quant: bool,
    },
    Ideogram46 {
        pipeline: Ideogram46Pipeline,
        defaults: Ideogram46Options,
    },
}

/// A set of sampling options for the selected pipeline.
#[derive(Debug, Clone)]
pub(super) enum DiffusionPlan {
    ZImage(ZImageOptions),
    Ernie(ErnieImageOptions),
    Ideogram46(Ideogram46Options),
    Tessera(tessera::Options),
}

/// Map a request onto the pipeline's options.
///
/// The request shape is checked here, before the generation slot is taken,
/// so a bad request fails fast instead of queueing behind a running
/// generation.
fn plan(defaults: DiffusionPlan, request: &Request) -> Result<DiffusionPlan, String> {
    if !matches!(defaults, DiffusionPlan::Tessera(_)) {
        request.single_image()?;
        request.validate_single_prompt()?;
    }
    match defaults {
        DiffusionPlan::Tessera(mut options) => {
            request.validate_pixel_inputs()?;
            if request.resolution()?.is_some_and(|v| v != tessera::GRID)
                || request.negative_prompt.is_some()
            {
                return Err(
                    "Tessera-small requires 16x16 and uses learned unconditional guidance".into(),
                );
            }
            options.steps = request.steps.unwrap_or(options.steps);
            options.seed = request.seed.unwrap_or(options.seed);
            options.guidance = request.guidance.unwrap_or(options.guidance);
            options.temperature = request.temperature.unwrap_or(options.temperature);
            if let Some(pixel) = &request.pixel_options {
                options.pixel = pixel.clone();
            }
            options.validate()?;
            Ok(DiffusionPlan::Tessera(options))
        }
        DiffusionPlan::ZImage(mut options) => {
            if request.guidance.is_some() {
                return Err("Z-Image has no CFG branch; guidance is not supported".into());
            }
            if let Some(resolution) = request.resolution()? {
                options.resolution = resolution;
            }
            if let Some(steps) = request.steps {
                options.steps = steps;
            }
            if let Some(seed) = request.seed {
                options.seed = seed as i64;
            }
            if options.steps == 0 || options.resolution == 0 || options.resolution % 16 != 0 {
                return Err("Z-Image needs positive steps and a resolution divisible by 16".into());
            }
            Ok(DiffusionPlan::ZImage(options))
        }
        DiffusionPlan::Ernie(mut options) => {
            if let Some(resolution) = request.resolution()? {
                options.resolution = resolution;
            }
            if let Some(steps) = request.steps {
                options.steps = steps;
            }
            if let Some(seed) = request.seed {
                options.seed = seed as i64;
            }
            if let Some(guidance) = request.guidance {
                if !guidance.is_finite() || guidance <= 0.0 {
                    return Err("guidance must be a finite positive number".into());
                }
                options.cfg_scale = guidance;
            }
            if options.steps == 0 || options.resolution == 0 || options.resolution % 16 != 0 {
                return Err(
                    "ERNIE-Image needs positive steps and a resolution divisible by 16".into(),
                );
            }
            Ok(DiffusionPlan::Ernie(options))
        }
        DiffusionPlan::Ideogram46(mut options) => {
            if request.guidance.is_some() {
                return Err("Ideogram 4.6 has no CFG branch; guidance is not supported".into());
            }
            if request.negative_prompt.is_some() {
                return Err("Ideogram 4.6 has no negative prompt branch".into());
            }
            let (width, height) = request.dimensions()?;
            if width.is_some() || height.is_some() {
                options.width = width;
                options.height = height;
            }
            if let Some(steps) = request.steps {
                options.steps = steps;
            }
            if let Some(seed) = request.seed {
                options.seed = seed;
            }
            options.validate()?;
            Ok(DiffusionPlan::Ideogram46(options))
        }
    }
}

/// Validate the command line for the image-generation server.
///
/// The HTTP request supplies the prompt. Each model validates its component
/// files and sampling defaults at startup.
pub(super) fn validate_server_options(
    kind: DiffusionKind,
    options: &CliOptions,
) -> Result<(), String> {
    if kind == DiffusionKind::Tessera {
        return crate::app::cli::tessera_options(options, true).map(|_| ());
    }
    if kind == DiffusionKind::Ideogram46
        && (options.image.is_some()
            || !options.references.is_empty()
            || options.edit
            || options.guidance.is_some()
            || options.cfg.is_some()
            || options.cfg_scale.is_some()
            || options.seed.is_some_and(|seed| seed < 0))
    {
        return Err(
            "Ideogram 4.6 HTTP requests supply reference images and sampling options per request"
                .into(),
        );
    }
    if options.prompt.is_some()
        || options.out.is_some()
        || options.overwrite
        || options.noise.is_some()
    {
        return Err(
            "HTTP image generation does not accept --prompt, --noise, --out or --overwrite; \
             supply prompts per request"
                .into(),
        );
    }
    if options
        .text_encoder
        .as_deref()
        .is_none_or(|path| path.as_os_str().is_empty())
    {
        return Err("image generation over HTTP requires --text-encoder".into());
    }
    if options
        .vae
        .as_deref()
        .is_none_or(|path| path.as_os_str().is_empty())
    {
        return Err("image generation over HTTP requires --vae".into());
    }
    if options.steps == Some(0) {
        return Err("--steps must be at least 1".into());
    }
    if let Some(resolution) = options.resolution {
        if resolution == 0 || resolution % 16 != 0 {
            return Err("--resolution must be positive and divisible by 16".into());
        }
    }
    Ok(())
}

impl DiffusionKind {
    /// Which model this DiT GGUF holds, if it is one of the served ones.
    ///
    /// The probe lives in the model layer because it is a fact about the
    /// weights, not about the entry point: the CLI and the server must
    /// agree on it, and the published ERNIE export mis-tags its
    /// `general.architecture` as `wan`.
    pub(super) fn detect(source: &dyn TensorSource) -> Option<Self> {
        if tessera::matches(source) {
            return Some(Self::Tessera);
        }
        if crate::models::diffusion::z_image::matches_signature(source) {
            return Some(Self::ZImage);
        }
        if crate::models::diffusion::ernie_image::matches_signature(source) {
            return Some(Self::Ernie);
        }
        if crate::models::diffusion::ideogram46::matches_signature(source) {
            return Some(Self::Ideogram46);
        }
        None
    }
}

/// The compute policy this model runs under.
///
/// A K-quant ERNIE DiT measures 2.2x slower on the device than on the CPU
/// (TODO-073), so the CLI pins such a model to the CPU and the HTTP path
/// has to make the same choice: the same weights must not answer
/// differently depending on the entry point.
pub(super) fn policy_for(
    kind: DiffusionKind,
    source: &dyn TensorSource,
    requested: ComputePolicy,
) -> ComputePolicy {
    match kind {
        DiffusionKind::Ernie if crate::models::diffusion::ernie_image::is_k_quant(source) => {
            ComputePolicy::Cpu
        }
        _ => requested,
    }
}

impl DiffusionBackend {
    /// Load the pipeline and take the request defaults from the command line.
    ///
    /// Z-Image and ERNIE-Image use separate text encoder and VAE files.
    pub(super) fn build(
        options: &CliOptions,
        kind: DiffusionKind,
        diffusion: Arc<dyn TensorSource>,
        threads: usize,
    ) -> Result<Self, String> {
        let components = || -> Result<_, String> {
            let text_path = options
                .text_encoder
                .as_deref()
                .filter(|path| !path.as_os_str().is_empty())
                .ok_or("image generation over HTTP requires --text-encoder")?;
            let vae_path = options
                .vae
                .as_deref()
                .filter(|path| !path.as_os_str().is_empty())
                .ok_or("image generation over HTTP requires --vae")?;
            let text = Arc::from(
                open_model_source(text_path, ComponentRole::Llm).map_err(|e| e.to_string())?,
            );
            let vae = Arc::from(
                open_model_source(vae_path, ComponentRole::Llm).map_err(|e| e.to_string())?,
            );
            Ok((text, vae))
        };
        match kind {
            DiffusionKind::Tessera => {
                let defaults = crate::app::cli::tessera_options(options, true)?;
                let pipeline =
                    tessera::Pipeline::load(diffusion, threads, options.compute_policy())?;
                Ok(Self::Tessera { pipeline, defaults })
            }
            DiffusionKind::ZImage => {
                let (text, vae) = components()?;
                let defaults = ZImageOptions {
                    steps: options.steps.unwrap_or(8),
                    resolution: options.resolution.unwrap_or(512),
                    seed: options.seed.unwrap_or(0),
                };
                let pipeline =
                    <ZImagePipeline as DiffusionPipeline>::load(diffusion, text, vae, threads)?;
                Ok(Self::ZImage { pipeline, defaults })
            }
            DiffusionKind::Ernie => {
                let (text, vae) = components()?;
                // The published ERNIE export is the Turbo one, and the CLI
                // picks the step count and the CFG scale from the same
                // "turbo" in the file name.
                let turbo = options
                    .model
                    .to_string_lossy()
                    .to_lowercase()
                    .contains("turbo");
                let defaults = ErnieImageOptions {
                    steps: options.steps.unwrap_or(if turbo { 8 } else { 32 }),
                    resolution: options.resolution.unwrap_or(512),
                    seed: options.seed.unwrap_or(0),
                    cfg_scale: options.cfg_scale.unwrap_or(if turbo { 1.0 } else { 5.0 }),
                };
                let k_quant = crate::models::diffusion::ernie_image::is_k_quant(diffusion.as_ref());
                let pipeline =
                    <ErnieImagePipeline as DiffusionPipeline>::load(diffusion, text, vae, threads)?;
                Ok(Self::Ernie {
                    pipeline,
                    defaults,
                    k_quant,
                })
            }
            DiffusionKind::Ideogram46 => {
                let (text, vae) = components()?;
                let (width, height) = if let Some(resolution) = options.resolution {
                    if options.width.is_some() || options.height.is_some() {
                        return Err(
                            "Ideogram 4.6 --resolution conflicts with --width/--height".into()
                        );
                    }
                    (Some(resolution), Some(resolution))
                } else {
                    (options.width, options.height)
                };
                let seed = u64::try_from(options.seed.unwrap_or(0))
                    .map_err(|_| "Ideogram 4.6 --seed must be non-negative".to_string())?;
                let defaults = Ideogram46Options {
                    width,
                    height,
                    steps: options.steps.unwrap_or(12),
                    seed,
                    references: Vec::new(),
                };
                let pipeline = Ideogram46Pipeline::load(diffusion, text, vae, threads)?;
                Ok(Self::Ideogram46 { pipeline, defaults })
            }
        }
    }

    /// The name this backend reports in the server's mode label.
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Tessera { .. } => "tessera",
            Self::ZImage { .. } => "z-image",
            Self::Ernie { .. } => "ernie-image",
            Self::Ideogram46 { .. } => "ideogram-4.6",
        }
    }

    /// The compute policy this backend actually runs under.
    ///
    /// A K-quant ERNIE DiT measures 2.2x slower on the device than on the
    /// CPU (TODO-073), so the CLI pins such a model to the CPU; the HTTP
    /// path has to make the same choice, otherwise the same weights would
    /// answer differently depending on the entry point.
    pub(super) fn compute_policy(&self, requested: ComputePolicy) -> ComputePolicy {
        match self {
            Self::Ernie { k_quant: true, .. } => ComputePolicy::Cpu,
            _ => requested,
        }
    }

    /// Resolve a request into the pipeline's options.
    ///
    /// Done before the generation slot is taken so a bad request does not
    /// queue behind a running one.
    pub(super) fn plan(&self, request: &Request) -> Result<DiffusionPlan, String> {
        let defaults = match self {
            Self::Tessera { defaults, .. } => DiffusionPlan::Tessera(defaults.clone()),
            Self::ZImage { defaults, .. } => DiffusionPlan::ZImage(*defaults),
            Self::Ernie { defaults, .. } => DiffusionPlan::Ernie(*defaults),
            Self::Ideogram46 { defaults, .. } => DiffusionPlan::Ideogram46(defaults.clone()),
        };
        plan(defaults, request)
    }

    /// Generate the image the plan describes.
    pub(super) fn generate(
        &self,
        plan: &DiffusionPlan,
        prompts: &[&str],
        preview: Option<&mut tessera::Preview<'_>>,
    ) -> Result<Vec<image::DynamicImage>, String> {
        match (self, plan) {
            (Self::Tessera { pipeline, .. }, DiffusionPlan::Tessera(options)) => Ok(pipeline
                .generate_batch(prompts, options, preview)?
                .into_iter()
                .map(Into::into)
                .collect()),
            (Self::ZImage { pipeline, .. }, DiffusionPlan::ZImage(options)) => {
                Ok(vec![crate::app::diffusion::into_rgb_image(
                    DiffusionPipeline::generate_rgb(pipeline, prompts[0], options)?,
                )?])
            }
            (Self::Ernie { pipeline, .. }, DiffusionPlan::Ernie(options)) => {
                Ok(vec![crate::app::diffusion::into_rgb_image(
                    DiffusionPipeline::generate_rgb(pipeline, prompts[0], options)?,
                )?])
            }
            (Self::Ideogram46 { pipeline, .. }, DiffusionPlan::Ideogram46(options)) => {
                Ok(vec![crate::app::diffusion::into_rgb_image(
                    DiffusionPipeline::generate_rgb(pipeline, prompts[0], options)?,
                )?])
            }
            _ => Err("the plan does not match the loaded model".into()),
        }
    }

    pub(super) fn supports_edits(&self) -> bool {
        matches!(self, Self::Ideogram46 { .. })
    }

    pub(super) fn ideogram_defaults(&self) -> Option<Ideogram46Options> {
        match self {
            Self::Ideogram46 { defaults, .. } => Some(defaults.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{plan, tessera, DiffusionKind, DiffusionPlan};
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    use crate::models::diffusion::ideogram46::Ideogram46Options;
    use crate::models::diffusion::{ernie_image::ErnieImageOptions, z_image::ZImageOptions};

    use super::super::image_generation::Request;

    fn request(json: &str) -> Request {
        serde_json::from_str(json).expect("the request must deserialize")
    }

    fn z_image_defaults() -> DiffusionPlan {
        DiffusionPlan::ZImage(ZImageOptions {
            steps: 8,
            resolution: 512,
            seed: 0,
        })
    }

    fn ernie_defaults() -> DiffusionPlan {
        DiffusionPlan::Ernie(ErnieImageOptions {
            steps: 32,
            resolution: 512,
            seed: 0,
            cfg_scale: 5.0,
        })
    }

    #[test]
    fn pixel_requests_validate_the_fixed_canvas_and_sampler_before_the_slot() {
        for fields in [
            serde_json::json!({"prompt":"x","size":"32x32"}),
            serde_json::json!({"prompt":"x","negative_prompt":"blur"}),
            serde_json::json!({"prompt":"x","steps":0}),
            serde_json::json!({"prompt":[]}),
            serde_json::json!({"prompt":"x","n":0}),
            serde_json::json!({"prompt":["x","y"],"n":9}),
            serde_json::json!({"prompt":"x","n":usize::MAX}),
            serde_json::json!({"prompt":"x","response_format":"url"}),
            serde_json::json!({"prompt":"x","pixel_options":{"canvas":[512]}}),
            serde_json::json!({"prompt":"x","pixel_options":{"canvas":vec![512;256]}}),
        ] {
            let request: Request = serde_json::from_value(fields).unwrap();
            assert!(plan(
                DiffusionPlan::Tessera(tessera::Options::default()),
                &request
            )
            .is_err());
        }
    }
    #[test]
    fn empty_prompts_and_pixel_options_only_apply_to_tessera() {
        for json in [
            r#"{"prompt":""}"#,
            r#"{"prompt":"cat","temperature":0}"#,
            r#"{"prompt":["", "second"], "n":2, "stream":true}"#,
            r#"{"prompt":"cat","stream":true}"#,
            r#"{"prompt":"cat","pixel_options":{"self_cond":false}}"#,
        ] {
            let req = request(json);
            assert!(plan(DiffusionPlan::Tessera(tessera::Options::default()), &req).is_ok());
            assert!(plan(z_image_defaults(), &req).is_err());
            assert!(plan(ernie_defaults(), &req).is_err());
        }
    }

    #[test]
    fn a_request_without_knobs_keeps_the_server_defaults() {
        let plan = plan(z_image_defaults(), &request(r#"{"prompt":"a red panda"}"#))
            .expect("the default request is valid");
        let super::DiffusionPlan::ZImage(options) = plan else {
            panic!("Z-Image must stay on the Z-Image pipeline");
        };
        assert_eq!(options.steps, 8);
        assert_eq!(options.resolution, 512);
        assert_eq!(options.seed, 0);
    }

    #[test]
    fn the_request_knobs_replace_the_defaults() {
        let plan = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","size":"256x256","steps":3,"seed":7}"#),
        )
        .expect("the request is valid");
        let super::DiffusionPlan::ZImage(options) = plan else {
            panic!("Z-Image must stay on the Z-Image pipeline");
        };
        assert_eq!(options.steps, 3);
        assert_eq!(options.resolution, 256);
        assert_eq!(options.seed, 7);
    }

    #[test]
    fn a_non_square_request_is_refused() {
        let error = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","size":"512x256"}"#),
        )
        .expect_err("a non-square image is not supported");
        assert!(error.contains("square"), "{error}");
    }

    #[test]
    fn a_resolution_that_the_latent_shape_cannot_hold_is_refused() {
        let error = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","size":"127x127"}"#),
        )
        .expect_err("the latent shape needs a multiple of 16");
        assert!(error.contains("divisible by 16"), "{error}");
    }

    #[test]
    fn z_image_has_no_cfg_branch() {
        let error = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","guidance":3.5}"#),
        )
        .expect_err("Z-Image does not take a guidance scale");
        assert!(error.contains("guidance"), "{error}");
    }

    #[test]
    fn ernie_takes_the_guidance_scale_as_its_cfg_scale() {
        let plan = plan(
            ernie_defaults(),
            &request(r#"{"prompt":"a red panda","guidance":2.5}"#),
        )
        .expect("ERNIE-Image has a CFG branch");
        let super::DiffusionPlan::Ernie(options) = plan else {
            panic!("ERNIE-Image must stay on the ERNIE-Image pipeline");
        };
        assert_eq!(options.cfg_scale, 2.5);
    }

    #[test]
    fn a_non_positive_guidance_scale_is_refused() {
        let error = plan(
            ernie_defaults(),
            &request(r#"{"prompt":"a red panda","guidance":0}"#),
        )
        .expect_err("a CFG scale of zero would disable the branch");
        assert!(error.contains("positive"), "{error}");
    }

    #[test]
    fn more_than_one_image_per_request_is_refused() {
        let error = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","n":2}"#),
        )
        .expect_err("the route returns one image");
        assert!(error.contains("n=1"), "{error}");
    }

    #[test]
    fn a_url_response_format_is_refused() {
        let error = plan(
            z_image_defaults(),
            &request(r#"{"prompt":"a red panda","response_format":"url"}"#),
        )
        .expect_err("the route returns base64");
        assert!(error.contains("b64_json"), "{error}");
    }

    fn ideogram_defaults() -> DiffusionPlan {
        DiffusionPlan::Ideogram46(Ideogram46Options {
            width: Some(256),
            height: Some(256),
            steps: 12,
            seed: 0,
            references: Vec::new(),
        })
    }

    #[test]
    fn ideogram_plan_takes_rectangles_and_sampling_knobs() {
        let plan = plan(
            ideogram_defaults(),
            &request(r#"{"prompt":"a red panda","size":"512x256","steps":3,"seed":7}"#),
        )
        .expect("the request is valid");
        let super::DiffusionPlan::Ideogram46(options) = plan else {
            panic!("Ideogram 4.6 must stay on the Ideogram 4.6 pipeline");
        };
        assert_eq!((options.width, options.height), (Some(512), Some(256)));
        assert_eq!(options.steps, 3);
        assert_eq!(options.seed, 7);
    }

    #[test]
    fn ideogram_rejects_cfg_and_negative_prompt() {
        for json in [
            r#"{"prompt":"a red panda","guidance":1.0}"#,
            r#"{"prompt":"a red panda","negative_prompt":"blur"}"#,
        ] {
            assert!(plan(ideogram_defaults(), &request(json)).is_err());
        }
    }

    #[test]
    fn ideogram_requires_both_dimensions_without_a_reference() {
        let mut defaults = ideogram_defaults();
        if let DiffusionPlan::Ideogram46(options) = &mut defaults {
            options.width = None;
            options.height = None;
        }
        let error = plan(defaults, &request(r#"{"prompt":"a red panda"}"#)).unwrap_err();
        assert!(error.contains("width and height"), "{error}");
        let error = plan(
            ideogram_defaults(),
            &request(r#"{"prompt":"a red panda","width":256}"#),
        )
        .unwrap_err();
        assert!(error.contains("both width and height"), "{error}");
    }

    #[test]
    fn ideogram_architecture_selects_the_ideogram_backend() {
        struct MetadataOnly(MetaValue);
        impl TensorSource for MetadataOnly {
            fn metadata(&self, key: &str) -> Option<&MetaValue> {
                (key == "general.architecture").then_some(&self.0)
            }
            fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }
        let source = MetadataOnly(MetaValue::String("ideogram46".into()));
        assert_eq!(
            DiffusionKind::detect(&source),
            Some(DiffusionKind::Ideogram46)
        );
    }

    #[test]
    fn ideogram_server_rejects_cli_only_reference_and_cfg_flags() {
        for extra in [
            vec!["--edit"],
            vec!["--reference", "ref.png"],
            vec!["--image", "ref.png"],
            vec!["--cfg", "2"],
        ] {
            let args: Vec<String> = [vec!["server", "--model", "dit.gguf"], extra]
                .concat()
                .into_iter()
                .map(String::from)
                .collect();
            let options = crate::app::parse_cli_options(&args).unwrap();
            assert!(
                super::validate_server_options(DiffusionKind::Ideogram46, &options).is_err(),
                "{args:?}"
            );
        }
    }
}
