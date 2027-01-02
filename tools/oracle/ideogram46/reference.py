"""Official Ideogram 4.6 dev Oracle. Run from repository root; see README.md.

Stages load one component at a time so the 35 GB BF16 package fits a 64 GB
host. The official implementation is pinned by commit and source hashes.
"""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
SOURCE_HASHES = {
    "modeling_ideogram4_6.py": "ba1157c8d99c27796f136caaa6a2f3a4a2ba353605ac6129c3bde961fa41085a",
    "pipeline_ideogram4_6.py": "7c0bc6fef46185c2e7d9fe3ea92c4ad5d7d44faec8e60c87a7b0b9e4bc37c43b",
    "scheduler.py": "834e695f0b2e5f6977edaa16708abe5ad2bff898bf3a3ac966e094e6d6b79e03",
    "autoencoder.py": "1e8dd28d5d3a4b88dceccf417e334e69dab84a785de1997bdfeebaf1c427ff2b",
    "latent_norm.py": "10e87017aaf6638350db20022bbe78ebde44d51538278dd3b681d26a4d0869ed",
    "constants.py": "ad63a4ae60061cf5a6f9bafe8756795ca0c33c9776b34ce3b818c94ca2de8757",
}
TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
MAX_TEXT_TOKENS = 2048


class Trace:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.records = []
        self.counts = {}
        jsonl = directory / "trace.jsonl"
        if jsonl.exists():
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                name = record["name"]
                self.counts[name] = max(self.counts.get(name, 0), record["occurrence"] + 1)

    def write(self, name, tensor):
        values = tensor.detach().float().cpu().contiguous().numpy()
        occurrence = self.counts.get(name, 0)
        self.counts[name] = occurrence + 1
        suffix = "" if occurrence == 0 else f".{occurrence}"
        path = self.directory / f"{name}{suffix}.f32"
        values.astype("<f4").tofile(path)
        self.records.append(
            dict(
                name=name,
                occurrence=occurrence,
                shape=list(values.shape),
                len=int(values.size),
                binary_path=str(path.resolve()),
            )
        )
        self._flush()

    def token_ids(self, name, ids):
        self.records.append(dict(name=name, shape=[len(ids)], len=len(ids), token_ids=list(ids)))
        self._flush()

    def write_planar(self, name, values):
        """Write a (C, H, W) tensor with the shared VAE trace's (H, W, C) label."""
        planar = values.detach().float().cpu().contiguous().numpy()
        channels, height, width = planar.shape
        occurrence = self.counts.get(name, 0)
        self.counts[name] = occurrence + 1
        suffix = "" if occurrence == 0 else f".{occurrence}"
        path = self.directory / f"{name}{suffix}.f32"
        planar.astype("<f4").tofile(path)
        self.records.append(
            dict(
                name=name,
                occurrence=occurrence,
                shape=[height, width, channels],
                len=int(planar.size),
                binary_path=str(path.resolve()),
            )
        )
        self._flush()

    def _flush(self):
        (self.directory / "trace.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.records), encoding="utf-8"
        )


def check_sources(oracle_source: Path):
    for name, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((oracle_source / "src/ideogram4" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match Ideogram {COMMIT}")


def prompt_text(prompt: str, has_references: bool) -> str:
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not has_references:
        text += "<|im_start|>assistant\n"
    return text


def tokenize(tokenizer, prompt: str, has_references: bool):
    ids = tokenizer(prompt_text(prompt, has_references), return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ][0]
    if ids.shape[0] > MAX_TEXT_TOKENS:
        raise ValueError(f"prompt has {ids.shape[0]} tokens, exceeds max_text_tokens={MAX_TEXT_TOKENS}")
    return ids


def load_text_encoder(model_dir: Path, dtype):
    config = Qwen3VLTextConfig.from_pretrained(model_dir / "text_encoder", local_files_only=True)
    with torch.device("meta"):
        model = Qwen3VLTextModel(config)
    weights = {}
    with safe_open(model_dir / "text_encoder" / "model.safetensors", framework="pt") as source:
        for name in source.keys():
            if name.startswith("language_model."):
                weights[name.removeprefix("language_model.")] = source.get_tensor(name).to(dtype)
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model.rotary_emb = type(model.rotary_emb)(config)
    model.eval()
    return model


def encode_text(model, ids):
    captured = {}
    handles = []
    for index in TAPS:
        def hook(_module, _args, output, index=index):
            captured[index] = output.detach()
        handles.append(model.layers[index].register_forward_hook(hook))
    positions = torch.arange(ids.shape[0])[None, None, :].expand(4, 1, -1)
    mask = torch.ones(1, ids.shape[0], dtype=torch.long)
    with torch.inference_mode():
        model(input_ids=ids[None], attention_mask=mask, position_ids=positions, use_cache=False)
    for handle in handles:
        handle.remove()
    stacked = torch.stack([captured[i] for i in TAPS], dim=0)
    stacked = stacked.permute(1, 2, 3, 0).reshape(ids.shape[0], -1)
    return stacked.to(torch.float32)


def reference_rgb(width: int, height: int):
    image = np.fromfunction(lambda y, x, c: (x * 3 + y * 5 + c * 17) % 256, (height, width, 3))
    return image.astype(np.uint8)


def encode_reference(ae, rgb: np.ndarray, latent_shift, latent_scale, trace, index=0):
    height, width = rgb.shape[:2]
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(torch.float32) / 127.5 - 1.0
    moments = ae.encoder(x)
    z = moments[:, :32].to(torch.float32)
    trace.write("ideogram46.vae.mean", z[0])
    patch_size = 2
    shift = latent_shift.view(patch_size, patch_size, 32).permute(2, 0, 1)
    scale = latent_scale.view(patch_size, patch_size, 32).permute(2, 0, 1)
    _, _, latent_h, latent_w = z.shape
    tiles = (1, latent_h // patch_size, latent_w // patch_size)
    z = (z - shift.repeat(tiles)) / scale.repeat(tiles)
    grid_h, grid_w = latent_h // 4, latent_w // 4
    tokens = (
        z.view(1, 32, grid_h, 4, grid_w, 4)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(grid_h * grid_w, 512)
    )
    trace.write(f"ideogram46.reference.{index}", tokens)
    return tokens, (grid_h, grid_w)


def decode_tokens(ae, tokens, grid_h, grid_w, latent_shift, latent_scale, trace):
    z = tokens * latent_scale + latent_shift
    z = z.view(grid_h, grid_w, 2, 2, 32).permute(4, 0, 2, 1, 3).reshape(1, 32, grid_h * 2, grid_w * 2)
    trace.write_planar("z_image.vae.mapped_latent", z[0])
    rgb = ae.decoder(z)[0]
    trace.write_planar("z_image.vae.rgb_channels", rgb)
    return rgb


def stage_tokenizer(args, trace):
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    fixtures = json.loads((Path(__file__).parent / "tokenizer-fixtures.json").read_text(encoding="utf-8"))
    for fixture in fixtures:
        ids = tokenize(tokenizer, fixture["prompt"], fixture["has_references"])
        assert ids.tolist() == fixture["ids"], fixture["prompt"]
    print(f"tokenizer fixtures match: {len(fixtures)} cases")


def stage_text(args, trace):
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    ids = tokenize(tokenizer, args.prompt, bool(args.reference))
    trace.token_ids("ideogram46.text.tokens", ids.tolist())
    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    model = load_text_encoder(args.model_dir, dtype)
    features = encode_text(model, ids)
    trace.write("ideogram46.text.features", features)
    print(f"text features: tokens={len(ids)} shape={tuple(features.shape)}")


def stage_vae(args, trace):
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
    from ideogram4.latent_norm import get_latent_norm

    ae = AutoEncoder(AutoEncoderParams())
    state = convert_diffusers_state_dict(load_file(str(args.model_dir / "vae/diffusion_pytorch_model.safetensors")))
    ae.load_state_dict(state, strict=True)
    ae.to(torch.float32).eval()
    shift, scale = get_latent_norm()

    rgb = reference_rgb(args.reference_width, args.reference_height)
    with torch.inference_mode():
        encode_reference(ae, rgb, shift, scale, trace)
    print(f"vae: reference={args.reference_width}x{args.reference_height}")


def stage_dit(args, trace, pipeline_module):
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
    from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

    text_dir = args.text_trace
    records = [json.loads(line) for line in (text_dir / "trace.jsonl").read_text().splitlines()]
    by_name = {r["name"]: r for r in records}
    text_record = by_name["ideogram46.text.features"]
    text_tokens = by_name["ideogram46.text.tokens"]["token_ids"]
    llm_features = np.fromfile(text_record["binary_path"], dtype="<f4").reshape(
        len(text_tokens), 13 * 4096
    )
    llm_features = torch.from_numpy(llm_features.copy())

    grid_h, grid_w = args.height // 16, args.width // 16
    num_images = grid_h * grid_w
    ref_features = None
    ref_grids = []
    if args.reference:
        vae_records = [json.loads(line) for line in (args.vae_trace / "trace.jsonl").read_text().splitlines()]
        ref = next(r for r in vae_records if r["name"] == "ideogram46.reference.0")
        ref_features = torch.from_numpy(np.fromfile(ref["binary_path"], dtype="<f4").reshape(-1, 512).copy())
        ref_grids = [tuple(args.reference_grid)]

    input_tokens = len(text_tokens) + (0 if ref_features is None else ref_features.shape[0]) + num_images
    positions = torch.zeros(input_tokens, 3, dtype=torch.long)
    indicator = torch.zeros(input_tokens, dtype=torch.long)
    segment_ids = torch.ones(input_tokens, dtype=torch.long)
    packed_text = torch.zeros(input_tokens, 13 * 4096)
    packed_ref = torch.zeros(input_tokens, 512)

    text_pos = torch.arange(len(text_tokens))
    positions[: len(text_tokens)] = torch.stack([text_pos] * 3, dim=1)
    indicator[: len(text_tokens)] = 3
    packed_text[: len(text_tokens)] = llm_features
    ref_start = len(text_tokens)
    if ref_features is not None:
        offset = 1
        grid_h_ref, grid_w_ref = ref_grids[0]
        ref_positions = []
        for row in range(grid_h_ref):
            for col in range(grid_w_ref):
                ref_positions.append([offset, offset + row, offset + col])
        ref_positions = torch.tensor(ref_positions)
        ref_positions = ref_positions - int(ref_positions.min()) + len(text_tokens)
        positions[ref_start : ref_start + ref_features.shape[0]] = ref_positions
        indicator[ref_start : ref_start + ref_features.shape[0]] = 5
        packed_ref[ref_start : ref_start + ref_features.shape[0]] = ref_features
    image_start = ref_start + (0 if ref_features is None else ref_features.shape[0])
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    image_pos = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + 65536
    positions[image_start:] = image_pos
    indicator[image_start:] = 2

    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    config = Ideogram4_6Config()
    state = {}
    for shard in sorted((args.model_dir / "transformer").glob("diffusion_pytorch_model-*.safetensors")):
        state.update(load_file(str(shard)))
    state = pipeline_module._fuse_diffusers_attention_keys(state)
    with torch.device("meta"):
        model = Ideogram4_6Transformer(config)
    inv_freq = 1.0 / (5_000_000 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256))
    weights = {k: v.to(dtype) for k, v in state.items()}
    del state
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model.rotary_emb.inv_freq = inv_freq
    model.eval()

    generator = torch.Generator().manual_seed(args.seed)
    z = torch.randn((num_images, 128), generator=generator)
    trace.write("ideogram46.noise", z)
    schedule = get_schedule_for_resolution((args.height, args.width), known_mean=1.25, std=2.25, alpha=0.25)
    intervals = make_step_intervals(args.steps)
    cond_len = image_start
    zeros = torch.zeros(cond_len, 128)
    with torch.inference_mode():
        for step in range(args.steps - 1, -1, -1):
            t_val = float(schedule(intervals[step + 1].unsqueeze(0)).item())
            s_val = float(schedule(intervals[step].unsqueeze(0)).item())
            packed = torch.cat([zeros, z], dim=0)[None]
            out = model(
                llm_features=packed_text[None].to(dtype),
                x=packed.to(dtype),
                ref_latents=packed_ref[None].to(dtype),
                t=torch.full((1,), t_val, dtype=torch.float32),
                position_ids=positions[None],
                segment_ids=segment_ids[None],
                indicator=indicator[None],
            )
            velocity = out[0, cond_len:].float()
            index = args.steps - 1 - step
            trace.write(f"ideogram46.velocity.{index}", velocity)
            z = z + velocity * (s_val - t_val)
            trace.write(f"ideogram46.latent.{index}", z)
            print(f"dit step {index + 1}/{args.steps} t={t_val:.6f} s={s_val:.6f}", flush=True)
        if args.decode:
            from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
            from ideogram4.latent_norm import get_latent_norm

            del model
            gc.collect()
            ae = AutoEncoder(AutoEncoderParams())
            ae.load_state_dict(
                convert_diffusers_state_dict(
                    load_file(str(args.model_dir / "vae/diffusion_pytorch_model.safetensors"))
                ),
                strict=True,
            )
            ae.to(torch.float32).eval()
            shift, scale = get_latent_norm()
            rgb = decode_tokens(ae, z, grid_h, grid_w, shift, scale, trace)
            pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(args.output_dir / "output.png")


def stage_pipeline(args, pipeline_module):
    from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
    from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
    from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    from types import SimpleNamespace

    text_language_model = load_text_encoder(args.model_dir, dtype)
    text_encoder = SimpleNamespace(language_model=text_language_model)
    state = {}
    for shard in sorted((args.model_dir / "transformer").glob("diffusion_pytorch_model-*.safetensors")):
        state.update(load_file(str(shard)))
    state = pipeline_module._fuse_diffusers_attention_keys(state)
    config = Ideogram4_6Config()
    with torch.device("meta"):
        transformer = Ideogram4_6Transformer(config)
    inv_freq = 1.0 / (5_000_000 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256))
    transformer.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=True, assign=True)
    transformer.rotary_emb.inv_freq = inv_freq
    transformer.eval()
    del state
    ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(
        convert_diffusers_state_dict(load_file(str(args.model_dir / "vae/diffusion_pytorch_model.safetensors"))),
        strict=True,
    )
    ae.to(dtype).eval()

    pipeline = Ideogram4_6Pipeline(
        conditional_transformer=transformer,
        text_encoder=text_encoder,
        text_tokenizer=tokenizer,
        autoencoder=ae,
        config=Ideogram4_6PipelineConfig(),
        device=device,
        dtype=dtype,
    )
    pipeline.text_encoder.language_model.to(device)
    pipeline.conditional_transformer.to(device)
    pipeline.autoencoder.to(device)
    references = None
    if args.reference:
        references = [[Image.open(path).convert("RGB") for path in args.reference]]
    images = pipeline(
        args.prompt,
        reference_images=references,
        height=args.height,
        width=args.width,
        num_steps=args.steps,
        seed=args.seed,
        snapback=args.snapback,
    )
    images[0].save(args.output_dir / "pipeline.png")
    print(f"pipeline saved {args.output_dir / 'pipeline.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--oracle-source", type=Path, required=True)
    parser.add_argument("--stage", choices=["tokenizer", "text", "vae", "dit", "pipeline"], required=True)
    parser.add_argument("--prompt", default="A red cube on a white table.")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["f32", "bf16"], default="f32")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reference", action="append", default=[])
    parser.add_argument("--reference-width", type=int, default=64)
    parser.add_argument("--reference-height", type=int, default=64)
    parser.add_argument("--reference-grid", type=int, nargs=2, default=[2, 2])
    parser.add_argument("--text-trace", type=Path)
    parser.add_argument("--vae-trace", type=Path)
    parser.add_argument("--snapback", action="store_true")
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()

    check_sources(args.oracle_source)
    sys.path.insert(0, str(args.oracle_source / "src"))
    import ideogram4.pipeline_ideogram4_6 as pipeline_module

    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace = Trace(args.output_dir)
    (args.output_dir / "run.json").write_text(
        json.dumps(
            dict(
                arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                oracle_commit=COMMIT,
                torch=torch.__version__,
                transformers=__import__("transformers").__version__,
                numpy=np.__version__,
            ),
            indent=2,
        )
        + "\n"
    )
    if args.stage == "tokenizer":
        stage_tokenizer(args, trace)
    elif args.stage == "text":
        stage_text(args, trace)
    elif args.stage == "vae":
        stage_vae(args, trace)
    elif args.stage == "dit":
        if args.text_trace is None:
            parser.error("--stage dit requires --text-trace")
        if args.reference and args.vae_trace is None:
            parser.error("--stage dit with --reference requires --vae-trace")
        stage_dit(args, trace, pipeline_module)
    else:
        stage_pipeline(args, pipeline_module)
    gc.collect()


if __name__ == "__main__":
    main()
