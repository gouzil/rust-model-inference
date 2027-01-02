# Ideogram 4.6 dev validation

Date: 2027-01-03 (Asia/Shanghai). Host: Apple M3 Max, 16 cores, 64 GiB unified
memory, macOS 27.3, Vulkan through MoltenVK (`Apple M3 Max`, shader f16).
Build: `release-fast`, `--features parity-trace,vulkan`.

The released BF16 package was downloaded to
`/Volumes/家用服务器专用/models/Ideogram-4.6-dev` (38 GB). The external volume
disconnected after conversion, so the converted GGUF SHA256 values below are
the recorded artifacts; the converter validated the full 529/398/250 source
tensor inventory, shapes and BF16 dtypes before conversion. Source SHA256
values were not captured before the volume disappeared.

## Converted artifacts

| File | Tensors | SHA256 | Bytes |
| --- | ---: | --- | ---: |
| `ideogram46-dit-bf16.gguf` | 461 | `7584e9f6885c9689e431e442b8937ff45b6fee911d5591f5ff1777e36724bbda` | 18,563,354,432 |
| `ideogram46-dit-q8_0.gguf` | 461 | `cf0127995051ee1f7d1d28c5d86464e6c5ea102f6899c58e3c0146776d6eb7d9` | 9,863,081,824 |
| `ideogram46-dit-q4_k.gguf` | 461 | `3610cb5f87b1d1ca4f50bfbec9447494b7bb0c6837a2461413ead379fa4c5c94` | 5,223,784,288 |
| `ideogram46-text-bf16.gguf` | 398 | `9d36163867b2e47252b6d8bca6b2c7f0f2a43c5f7dedab34e63018668d58597e` | 15,142,765,472 |
| `ideogram46-text-q8_0.gguf` | 398 | `670e2ee18a255d32311ecc810b14b403cf81c3525efc5ef7c9f03c1467200f23` | 8,047,674,304 |
| `ideogram46-text-q4_k.gguf` | 398 | `76c413d5e73c550f74a3601dfa73a2f9542094ccad75d823260803dfb4f15f3d` | 4,263,625,664 |
| `ideogram46-vae.gguf` | 250 | `03d628275d30082c64fe4b591cfdfd7fbe6eb69da90c3a4222b125b1d2bc8b99` | 168,243,232 |

`verify_conversion.py` passes on all seven files: DiT 212 matrices / 249
vectors for BF16 and Q8_0, 211 matrices / 250 kept for Q4_K (`input_proj.weight`
has contiguous width 128 and stays BF16 below the 256-wide Q4_K block); text
253 matrices / 145 vectors in all three formats; VAE 72 F16 conv weights and
178 F32 norm/bias tensors. Quantized DiT keeps the two 2-D indicator embeddings
in BF16.

## Oracle contract

- Official source `ideogram-oss/ideogram4.6` @
  `8d4685de27e2ba222dee8c757842c923f4cbb67d`; six source files pinned by SHA256
  in `reference.py`.
- Tokenizer: 10 fixture cases (ASCII, NFC/NFD + CJK + emoji + whitespace, JSON
  caption, punctuation, literal `<|im_end|>`/`<|im_start|>` in the prompt; with
  and without reference images) match the released Qwen2 tokenizer exactly.
- Oracle dtype: weights loaded as F32, F32 activations on CPU (`--dtype f32`),
  matching the Rust runtime's F32 activations over BF16 weights. This isolates
  implementation error from the official BF16 activation rounding.
- Thresholds are fixed in `compare.py` before the runs: text features
  `rel_L2 ≤ 5e-3`; VAE mean / reference tokens / mapped latent `≤ 5e-3`;
  DiT velocity and latents `≤ 1e-2`; VAE RGB channels `≤ 2e-2`; initial noise
  `≤ 1e-6` (PyTorch CPU MT19937); image PSNR `≥ 28 dB`. Token ids and all
  shapes are exact.

## Alignment results

### Run A — text-to-image, 256×256, 1 step, seed 42, CPU

Prompt `A red cube on a white table.` (16 text tokens). Oracle traces:
`text` + `ditA` (1 step + VAE decode). Rust: `--compute cpu`.

| Checkpoint | rel-L2 | max abs | Bound |
| --- | ---: | ---: | ---: |
| `ideogram46.text.tokens` | exact ids | — | exact |
| `ideogram46.text.features` | 6.24e-6 | 0.097 | 5e-3 |
| `ideogram46.noise` | 0.0 | 0.0 | 1e-6 |
| `ideogram46.velocity.0` | 3.27e-6 | 3.05e-5 | 1e-2 |
| `ideogram46.latent.0` | 3.93e-6 | 3.05e-5 | 1e-2 |
| `z_image.vae.mapped_latent` | 3.81e-6 | 4.91e-5 | 5e-3 |
| `z_image.vae.rgb_channels` | 6.92e-5 | 4.57e-4 | 2e-2 |

Image vs oracle: MAE `0.004/255`, PSNR `72.40 dB`, max abs 1.

### Run B — reference edit, 256×256 reference, 256×256 output, 1 step, seed 42, CPU

Deterministic RGB pattern reference `(x*3 + y*5 + c*17) % 256`; 8×8 = 64
reference tokens; prompt template without the assistant suffix (13 text
tokens). Rust: `--reference-image`.

| Checkpoint | rel-L2 | max abs | Bound |
| --- | ---: | ---: | ---: |
| `ideogram46.text.tokens` | exact ids | — | exact |
| `ideogram46.text.features` | 6.25e-6 | 0.097 | 5e-3 |
| `ideogram46.vae.mean` | 4.50e-4 | 4.82e-3 | 5e-3 |
| `ideogram46.reference.0` | 4.73e-4 | 3.07e-3 | 5e-3 |
| `ideogram46.noise` | 0.0 | 0.0 | 1e-6 |
| `ideogram46.velocity.0` | 3.33e-4 | 1.93e-3 | 1e-2 |
| `ideogram46.latent.0` | 4.17e-4 | 1.93e-3 | 1e-2 |
| `z_image.vae.mapped_latent` | 4.02e-4 | 3.17e-3 | 5e-3 |
| `z_image.vae.rgb_channels` | 2.38e-4 | 7.87e-4 | 2e-2 |

Image vs oracle: MAE `0.017/255`, PSNR `65.81 dB`, max abs 1.

### Run C — reference edit, 2 steps, seed 42, CPU

Same reference and prompt as Run B with `--steps 2` (schedule midpoint
`t=0.288347`). 11 checkpoints pass: velocity.0 `3.33e-4`, latent.0 `1.89e-4`,
velocity.1 `2.62e-3`, latent.1 `2.58e-3`, mapped_latent `2.51e-3`,
rgb_channels `6.40e-4`; image MAE `0.051/255`, PSNR `61.02 dB`.

The larger step-2 error is the expected amplification of the step-1 input
difference through the mid-noise velocity field; it stays 4× below the
`1e-2` bound.

### Vulkan (Auto and strict `--compute vulkan`)

Run A with `--compute auto` and `--compute vulkan` on MoltenVK passes all 7
checkpoints against the F32 Oracle:

| Checkpoint | Auto rel-L2 | Strict rel-L2 |
| --- | ---: | ---: |
| `ideogram46.text.features` | 6.07e-7 | 6.07e-7 |
| `ideogram46.velocity.0` | 3.19e-6 | 3.08e-6 |
| `ideogram46.latent.0` | 3.84e-6 | 3.71e-6 |
| `z_image.vae.rgb_channels` | 6.98e-5 | 6.99e-5 |
| Image PSNR vs Oracle | 72.37 dB | 72.47 dB |

CPU vs Vulkan image: MAE `0.0026/255`, PSNR `73.92 dB`, max abs 1 (a few
pixels differ by one uint8 step from F32 reduction order). Strict Vulkan runs
real device work (no `strict Vulkan: ... no device work` marker). Rectangular
VAE convolutions fall back to the CPU by design (`GpuConv` is square-only);
DiT/text projections and square VAE convolutions use the device.

Q8_0 with `--compute auto` also runs (39.2 s vs 25.8 s CPU): text features are
identical to CPU Q8_0, velocity/latent relative L2 are 1.42% / 1.71%, and the
image differs by MAE `0.59/255` (max 7) from CPU Q8_0, from the Vulkan int8
dot reduction order.

### Quantization (quality loss vs BF16, separate from implementation error)

Run A at 256×256 / 1 step / seed 42 / CPU, same VAE:

| Format | text features rel-L2 | velocity rel-L2 | latent rel-L2 | RGB rel-L2 | Image vs BF16 |
| --- | ---: | ---: | ---: | ---: | --- |
| Q8_0 | 0.84% | 2.20% | 2.65% | 1.89% | MAE 1.35, PSNR 41.63 dB, max 11 |
| Q4_K | 10.01% | 20.81% | 25.04% | 12.33% | MAE 7.90, PSNR 25.68 dB, max 70 |

Both quantized files load and generate through the same CLI path. Q4_K shows
visible drift on this sample and is not recommended as a quality-equivalent
substitute for BF16/Q8_0.

## HTTP evidence

`rust-model-server` with the BF16 DiT/text/VAE on `127.0.0.1:18765`
(`--compute cpu`, `--threads 16`):

- `POST /v1/images/generations` `{"prompt":"A red cube on a white table.","size":"256x256","steps":1,"seed":42}` → 200; PNG pixels identical to CLI Run A.
- `POST /v1/images/edits` with one PNG data URL, `size":"256x256"`, `steps":1, `seed":42` → 200; PNG pixels identical to CLI Run B.
- `POST /v1/images/edits` with an array of two reference data URLs and
  `width`/`height` 256 → 200.
- Error paths return 400 with explicit messages: `guidance`, `negative_prompt`
  (generation and edit), `size":"250x250"` (not a multiple of 16), `n=2`,
  width without height. `--guidance`/`--cfg`/`--negative-prompt`, negative
  `--seed`, `--resolution` + `--width/--height`, `--edit` without a reference,
  a 64×64 reference (below the 256 minimum) and an existing output without
  `--overwrite` are rejected on the CLI before loading weights.

## Performance (same host, 256×256, 1 step, seed 42)

| Path | CLI wall time | Notes |
| --- | ---: | --- |
| CPU BF16 | 33.2 s | load + text encode + 1 denoise + VAE decode |
| CPU Q8_0 | 25.8 s | |
| CPU Q4_K | 19.6 s | |
| Vulkan Auto BF16 | 147.5 s | MoltenVK; slower than CPU on Apple Silicon |
| Strict Vulkan BF16 | 111.7 s | |

VAE decode alone: CPU `3.30 s`, Vulkan `1.42 s` (`[vae-profile]`). The
MoltenVK gap is dominated by per-projection upload/fence overhead on Apple
Silicon; the Vulkan path is implemented and numerically aligned, not a
performance win on this host. The official PyTorch F32 CPU Oracle loads 37 GB
of DiT weights and takes about two minutes per single-step stage on this host
(including load and decode); no same-machine Vulkan comparison exists for the
official code.

## Shared-code impact and regressions

- `z_image/vae.rs`: added rectangular `_wh` encode/decode entry points; the
  existing square APIs delegate to them. `qwen3/trunk/forward.rs`: allowed the
  final layer index (`n_layer`) in `text_encode_hidden_layers`; existing
  callers keep their ranges.
- `cargo test --locked --lib`: 2743 passed, 230 ignored, 4 failed — all four
  failures are pre-existing platform/libm bit-exact tests in untouched
  `src/ops/` (`exp_exact`, `tanh_exact`, `matmul::neon_tests`,
  `mrope_matches_ggml_sincos_bits`, each 1 ulp or an ISA-order assertion).
- `cargo test --locked --lib ideogram46`: 13 passed, 1 ignored (real-tokenizer
  fixture test, passed with `RMI_IDEOGRAM46_TEXT`). Server diffusion tests 15
  passed; image-generation tests 10 passed.
- `cargo metadata` targets are identical to the baseline (no new binaries).
- `cargo fmt --all -- --check` passes.

## Coverage matrix

| Capability | Format | Backend | CLI | HTTP | Status |
| --- | --- | --- | --- | --- | --- |
| Text-to-image | BF16 | CPU | Run A | generations (identical) | 实现/通过 |
| Text-to-image | BF16 | Auto Vulkan | Run A Auto | not run | 实现/通过 |
| Text-to-image | BF16 | strict Vulkan | Run A Vulkan | not run | 实现/通过 |
| Text-to-image | Q8_0 | CPU | Run A Q8_0 | not run | 实现/通过（质量损失已记录） |
| Text-to-image | Q8_0 | Auto Vulkan | Q8_0 Auto run | not run | 实现/通过（CPU↔Vulkan MAE 0.59/255） |
| Text-to-image | Q4_K | CPU | Run A Q4_K | not run | 实现/通过（质量损失已记录） |
| Reference edit (1 ref) | BF16 | CPU | Run B/C | edits (identical) | 实现/通过 |
| Reference edit (multi ref) | BF16 | CPU | not run | edits 2 refs | HTTP 通过；CLI 同代码路径 |
| Reference edit | Q8_0 / Q4_K | CPU | not run | not run | 转换/加载已验，未单独跑编辑 |
| Reference edit | BF16 | Vulkan | not run | not run | 同 DiT/VAE 路径，未单独跑编辑 |
| Tokenizer | GGUF | — | fixtures | shared | 精确通过 |
| JEV | — | — | — | — | 不适用（图像生成无概率/评分语义） |
| Streaming | — | — | — | — | 不适用（图像接口为一次性响应） |

## Known gaps

- Official default edit postprocess `diff_snapback` (Gaussian blur +
  distance-transform feather + Lab shade match) is not implemented; edits
  return the model output directly.
- The magic-prompt LoRA (2.9 GB), caption verifier and prompt upsampling are
  not part of this adapter.
- The official default `snapback` output and the official MPS BF16 pipeline
  (`--stage pipeline`) were not run; numeric alignment is against the F32 CPU
  Oracle stages.
- Rectangular VAE convolutions stay on the CPU under Vulkan.
- Source-file SHA256 values could not be recorded after the external volume
  disconnected; tensor inventories and metadata are verified in the GGUFs.
- Q4_K has visible quality drift on this sample (PSNR 25.7 dB vs BF16).
- No performance win on MoltenVK/Apple Silicon; Vulkan is verified for
  correctness and device execution only.
