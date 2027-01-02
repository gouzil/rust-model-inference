# Ideogram 4.6 dev adaptation and Oracle

This adapter targets the released **BF16** `ideogram-ai/Ideogram-4.6-dev`
package (ModelScope, mirrored on Hugging Face). It registers `ideogram46`
explicitly, reuses the Qwen3-VL text encoder (language tower only), the shared
Flux2 VAE (`ideogram46_vae`), and owns its single-stream 34-layer DiT, MRoPE,
reference-latent packing and resolution-aware logit-normal flow sampler.
The model is released under the non-commercial Ideogram 4.6 license; respect
the terms in `LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL`.

## Fixed inputs

- Model: <https://modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev>
- Official source: <https://github.com/ideogram-oss/ideogram4.6>
- Oracle commit: `8d4685de27e2ba222dee8c757842c923f4cbb67d`
- Source file hashes are enforced by `reference.py`.
- Components (source tensors → GGUF tensors):
  - DiT `transformer/diffusion_pytorch_model-0000{1,2}-of-00002.safetensors`
    — 529 BF16 tensors → 461 GGUF tensors (`attention.to_{q,k,v}` fused into
    `attention.qkv`, `to_out.0` renamed `attention.o`); 212 matrices and 249
    vectors/biases.
  - Text `text_encoder/model.safetensors` — the 398 `language_model.*` BF16
    tensors (Qwen3-VL-8B language tower; the vision tower is unused).
  - VAE `vae/diffusion_pytorch_model.safetensors` — 250 tensors rewritten to
    the shared Flux2 VAE layout (conv weights F16, norms/biases F32).
  - Tokenizer `tokenizer/tokenizer.json` — Qwen2 BPE, NFC normalizer,
    151,936 tokens, 151,387 merges.
- DiT contract: `emb_dim=4608`, 34 layers, 18 heads × 256, FFN 12288,
  `adaln_dim=512`, `in_channels=128`, `ref_in_channels=512`,
  `llm_features_dim=53248` (13 Qwen3-VL hidden taps), `rope_theta=5e6`,
  interleaved MRoPE sections `[24,20,20]`, RMSNorm eps `1e-5`, final
  LayerNorm eps `1e-6`.
- Qwen3-VL taps: layers `0,3,6,...,35` (Transformers `hidden_states`
  indices `1,4,...,36`). Each token's features are concatenated in
  **`[token][hidden][tap]`** order (tap fastest), matching the official
  `permute(1,2,3,0).reshape(...)`.
- Text template: `<|im_start|>user\n{prompt}<|im_end|>\n` plus
  `<|im_start|>assistant\n` only when there are no reference images.
- Sampling: CFG-free `V4_6_TURBO_12` defaults (`steps=12`, `mu=1.25`,
  `std=2.25`, `alpha=0.25`), logit-normal schedule clamped to
  `[1/(1+exp(9)), 1/(1+exp(-7.5))]`, linear step intervals, Euler update
  `z += v * (s - t)`. Initial noise is PyTorch CPU MT19937 (`seed`).
- Geometry: output sides are multiples of 16 in `256..=8192`, area
  ≤ `4096²`, aspect ≤ 6. Reference sides snap to multiples of 32 (floor,
  min 256) with area ≤ `4096²`; total reference tokens ≤ 20480. With
  reference images and no explicit size, the output grid follows the first
  snapped reference and the final image is resized back to that reference's
  exact size (bicubic). Latent shift/scale constants are the 128 values of
  the official `latent_norm.py`.

## Convert

Run Python modules from the repository root in a repository-local venv.
`MODEL` is the directory holding `transformer/`, `text_encoder/`, `vae/` and
`tokenizer/`.

```sh
python -m tools.converter.ideogram46.convert_ideogram46 "$MODEL" "$OUT" --quant bf16
python -m tools.converter.ideogram46.convert_ideogram46 "$MODEL" "$OUT" --quant q8_0
python -m tools.converter.ideogram46.convert_ideogram46 "$MODEL" "$OUT" --quant q4_k
python -m tools.oracle.ideogram46.verify_conversion "$OUT" --output target/ideogram46-conversion.json
```

Outputs `ideogram46-dit-<quant>.gguf`, `ideogram46-text-<quant>.gguf` and
`ideogram46-vae.gguf`. `--quant` applies to the DiT and text encoder; the VAE
is always F16 convolutions + F32 norms/biases. The two 2-D indicator
embeddings stay BF16 in the quantized DiT. Existing output files are never
replaced.

## Run (CLI and HTTP)

```sh
cargo build --offline --profile release-fast --bin rust-model-inference --bin rust-model-server

target/release-fast/rust-model-inference \
  --model "$OUT/ideogram46-dit-bf16.gguf" \
  --text-encoder "$OUT/ideogram46-text-bf16.gguf" \
  --vae "$OUT/ideogram46-vae.gguf" \
  --prompt 'A red cube on a white table.' \
  --width 256 --height 256 --steps 1 --seed 42 --threads 16 --out target/ideogram46.png

target/release-fast/rust-model-inference \
  --model "$OUT/ideogram46-dit-bf16.gguf" \
  --text-encoder "$OUT/ideogram46-text-bf16.gguf" \
  --vae "$OUT/ideogram46-vae.gguf" \
  --prompt 'A red cube on a white table.' \
  --reference-image reference.png --width 256 --height 256 --steps 2 --seed 42 \
  --threads 16 --out target/ideogram46-edit.png
```

`--resolution N` is a shortcut for `--width N --height N` and conflicts with
explicit dimensions. `--image`, `--reference` and `--reference-image` add
reference images (one or many). `--guidance`/`--cfg`/`--negative-prompt` are
rejected because the model has no CFG branch. `--edit` requires at least one
reference image.

The server selects the backend from the DiT architecture and serves
`POST /v1/images/generations` and (for Ideogram 4.6 only)
`POST /v1/images/edits`:

```sh
target/release-fast/rust-model-server \
  --model "$OUT/ideogram46-dit-bf16.gguf" \
  --text-encoder "$OUT/ideogram46-text-bf16.gguf" \
  --vae "$OUT/ideogram46-vae.gguf" \
  --host 127.0.0.1 --port 8080 --threads 16 --compute cpu
```

Edits accept `image` as one data URL or an array of data URLs, optional
`size` (`WIDTHxHEIGHT`) or `width`+`height`, `steps` and `seed`. Responses are
`n=1`, `b64_json`. HTTP and CLI produce identical pixels on the CPU path.

### Vulkan

Build with `--features vulkan` and pass `--compute auto` or `--compute vulkan`.
DiT and text linear projections use the shared Vulkan linear executor with
F32 activations; square VAE convolutions use the shared F16 Vulkan conv path.
Rectangular VAE convolutions fall back to the CPU (the shared `GpuConv` path
is square-only). Attention uses the shared online-attention device path when
available and the CPU SIMD path otherwise. `--compute vulkan` is strict: a
missing device is an error.

## Oracle stages

The official Python package is large (~35 GB BF16, 32 GB text in F32); each
stage loads one component at a time. Traces use the repository's JSONL +
`<name>[.<occurrence>].f32` format.

```sh
MODEL=/path/to/Ideogram-4.6-dev
ORACLE=/path/to/ideogram4.6   # commit 8d4685de
PY=python                     # torch, transformers>=5.7, safetensors, pillow, opencv, accelerate, peft, bitsandbytes, requests

$PY tools/oracle/ideogram46/reference.py "$MODEL" out/tokenizer --oracle-source "$ORACLE" --stage tokenizer
$PY tools/oracle/ideogram46/reference.py "$MODEL" out/text --oracle-source "$ORACLE" --stage text --dtype f32 --device cpu
$PY tools/oracle/ideogram46/reference.py "$MODEL" out/vae --oracle-source "$ORACLE" --stage vae --dtype f32 --device cpu --reference-width 256 --reference-height 256
$PY tools/oracle/ideogram46/reference.py "$MODEL" out/dit --oracle-source "$ORACLE" --stage dit --dtype f32 --device cpu --text-trace out/text --vae-trace out/vae --reference ref256.png --reference-grid 8 8 --steps 2 --decode
$PY tools/oracle/ideogram46/compare.py out/text out/vae out/dit rust-trace-dir --dtype f32 \
  --image-oracle out/dit/output.png --image-actual rust.png
```

`--stage dit` accepts `--steps`, `--seed`, `--width/--height`, `--reference`
(repeatable, used only for the reference-template token count) and
`--reference-grid HEIGHT WIDTH`. `--decode` loads the VAE after sampling and
writes `z_image.vae.mapped_latent` / `z_image.vae.rgb_channels` and
`output.png`. `--stage pipeline` runs the official `Ideogram4_6Pipeline`
end-to-end (`--device mps --dtype bf16` is the fast path).

Discrete contracts (token ids, shapes, metadata) are exact. Floating-point
checkpoints use fixed relative-L2 bounds in `compare.py`; image output uses
PSNR ≥ 28 dB. See `validation.md` for the measured results and thresholds.
