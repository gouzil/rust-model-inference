"""Convert the released Ideogram 4.6 dev package to three GGUFs.

python -m tools.converter.ideogram46.convert_ideogram46 MODEL_DIRECTORY OUTPUT_DIRECTORY

The DiT and Qwen3-VL text encoder are emitted as BF16 by default and can be
quantized to Q8_0 or Q4_K with ``--quant``.  The Flux2 VAE keeps its conv
weights in F16 (BF16 values below F16's range round to zero) and its
norms/biases in F32.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from tools.converter.utils.gguf import (
    GGML_BF16, GGML_F16, GGML_F32, GgufWriter, open_safetensors,
)
from tools.converter.utils.quantize_gguf import quantize_gguf

ARCH = "ideogram46"
VAE_ARCH = "ideogram46_vae"

DIT_LAYERS = 34
DIT_EMBED = 4608
DIT_HEADS = 18
DIT_HEAD_DIM = 256
DIT_FFN = 12288
DIT_ADALN = 512
DIT_IN_CHANNELS = 128
DIT_REF_CHANNELS = 512
DIT_LLM_FEATURES = 4096 * 13

TEXT_LAYERS = 36
TEXT_EMBED = 4096
TEXT_HEADS = 32
TEXT_KV_HEADS = 8
TEXT_HEAD_DIM = 128
TEXT_FFN = 12288
TEXT_VOCAB = 151936

QWEN_TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


def _dit_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {
        "adaln_proj.bias": (DIT_ADALN,),
        "adaln_proj.weight": (DIT_ADALN, DIT_EMBED),
        "embed_image_indicator.weight": (2, DIT_EMBED),
        "final_layer.adaln_modulation.bias": (DIT_EMBED,),
        "final_layer.adaln_modulation.weight": (DIT_EMBED, DIT_ADALN),
        "final_layer.linear.bias": (DIT_IN_CHANNELS,),
        "final_layer.linear.weight": (DIT_IN_CHANNELS, DIT_EMBED),
        "input_proj.bias": (DIT_EMBED,),
        "input_proj.weight": (DIT_EMBED, DIT_IN_CHANNELS),
        "llm_cond_norm.weight": (DIT_LLM_FEATURES,),
        "llm_cond_proj.bias": (DIT_EMBED,),
        "llm_cond_proj.weight": (DIT_EMBED, DIT_LLM_FEATURES),
        "ref_latent_proj.bias": (DIT_EMBED,),
        "ref_latent_proj.weight": (DIT_EMBED, DIT_REF_CHANNELS),
        "reference_latent_indicator.weight": (2, DIT_EMBED),
        "t_embedding.mlp_in.bias": (DIT_EMBED,),
        "t_embedding.mlp_in.weight": (DIT_EMBED, DIT_EMBED),
        "t_embedding.mlp_out.bias": (DIT_EMBED,),
        "t_embedding.mlp_out.weight": (DIT_EMBED, DIT_EMBED),
    }
    for layer in range(DIT_LAYERS):
        prefix = f"layers.{layer}"
        for suffix, shape in {
            "adaln_modulation.bias": (4 * DIT_EMBED,),
            "adaln_modulation.weight": (4 * DIT_EMBED, DIT_ADALN),
            "attention.norm_k.weight": (DIT_HEAD_DIM,),
            "attention.norm_q.weight": (DIT_HEAD_DIM,),
            "attention.to_k.weight": (DIT_EMBED, DIT_EMBED),
            "attention.to_out.0.weight": (DIT_EMBED, DIT_EMBED),
            "attention.to_q.weight": (DIT_EMBED, DIT_EMBED),
            "attention.to_v.weight": (DIT_EMBED, DIT_EMBED),
            "attention_norm1.weight": (DIT_EMBED,),
            "attention_norm2.weight": (DIT_EMBED,),
            "feed_forward.w1.weight": (DIT_FFN, DIT_EMBED),
            "feed_forward.w2.weight": (DIT_EMBED, DIT_FFN),
            "feed_forward.w3.weight": (DIT_FFN, DIT_EMBED),
            "ffn_norm1.weight": (DIT_EMBED,),
            "ffn_norm2.weight": (DIT_EMBED,),
        }.items():
            shapes[f"{prefix}.{suffix}"] = shape
    return shapes


def _text_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {
        "token_embd.weight": (TEXT_VOCAB, TEXT_EMBED),
        "output_norm.weight": (TEXT_EMBED,),
    }
    for layer in range(TEXT_LAYERS):
        prefix = f"blk.{layer}"
        for suffix, shape in {
            "attn_k.weight": (TEXT_KV_HEADS * TEXT_HEAD_DIM, TEXT_EMBED),
            "attn_k_norm.weight": (TEXT_HEAD_DIM,),
            "attn_norm.weight": (TEXT_EMBED,),
            "attn_output.weight": (TEXT_EMBED, TEXT_HEADS * TEXT_HEAD_DIM),
            "attn_q.weight": (TEXT_HEADS * TEXT_HEAD_DIM, TEXT_EMBED),
            "attn_q_norm.weight": (TEXT_HEAD_DIM,),
            "attn_v.weight": (TEXT_KV_HEADS * TEXT_HEAD_DIM, TEXT_EMBED),
            "ffn_down.weight": (TEXT_EMBED, TEXT_FFN),
            "ffn_gate.weight": (TEXT_FFN, TEXT_EMBED),
            "ffn_norm.weight": (TEXT_EMBED,),
            "ffn_up.weight": (TEXT_FFN, TEXT_EMBED),
        }.items():
            shapes[f"{prefix}.{suffix}"] = shape
    return shapes


def _vae_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "bn.running_mean": (128,),
        "bn.running_var": (128,),
    }

    def conv(name: str, input_channels: int, output_channels: int, kernel: int = 3) -> None:
        shapes[name + ".weight"] = (output_channels, input_channels, kernel, kernel)
        shapes[name + ".bias"] = (output_channels,)

    def norm(name: str, channels: int) -> None:
        shapes[name + ".weight"] = (channels,)
        shapes[name + ".bias"] = (channels,)

    def block(name: str, input_channels: int, output_channels: int) -> None:
        for index in (1, 2):
            channels = input_channels if index == 1 else output_channels
            norm(f"{name}.norm{index}", channels)
            conv(f"{name}.conv{index}", channels, output_channels)
        if input_channels != output_channels:
            conv(f"{name}.nin_shortcut", input_channels, output_channels, 1)

    for mode in ("encoder", "decoder"):
        first = 128 if mode == "encoder" else 512
        conv(f"{mode}.conv_in", 3 if mode == "encoder" else 32, first)
        for index in (1, 2):
            block(f"{mode}.mid.block_{index}", 512, 512)
        norm(f"{mode}.mid.attn_1.norm", 512)
        for name in ("q", "k", "v", "proj_out"):
            conv(f"{mode}.mid.attn_1.{name}", 512, 512, 1)
        norm(f"{mode}.norm_out", 512 if mode == "encoder" else 128)
        conv(
            f"{mode}.conv_out",
            512 if mode == "encoder" else 128,
            64 if mode == "encoder" else 3,
        )
    conv("encoder.quant_conv", 64, 64, 1)
    conv("post_quant_conv", 32, 32, 1)
    for stage, input_channels, output_channels in (
        (0, 128, 128),
        (1, 128, 256),
        (2, 256, 512),
        (3, 512, 512),
    ):
        for index in range(2):
            block(
                f"encoder.down.{stage}.block.{index}",
                input_channels if index == 0 else output_channels,
                output_channels,
            )
        if stage != 3:
            conv(
                f"encoder.down.{stage}.downsample.conv",
                output_channels,
                output_channels,
            )
    for stage, input_channels, output_channels in (
        (3, 512, 512),
        (2, 512, 512),
        (1, 512, 256),
        (0, 256, 128),
    ):
        for index in range(3):
            block(
                f"decoder.up.{stage}.block.{index}",
                input_channels if index == 0 else output_channels,
                output_channels,
            )
        if stage != 0:
            conv(
                f"decoder.up.{stage}.upsample.conv",
                output_channels,
                output_channels,
            )
    return shapes


def validate_dit_config(config: dict) -> None:
    expected = {
        "adaln_dim": DIT_ADALN,
        "attention_head_dim": DIT_HEAD_DIM,
        "in_channels": DIT_IN_CHANNELS,
        "intermediate_size": DIT_FFN,
        "llm_features_dim": DIT_LLM_FEATURES,
        "mrope_section": [24, 20, 20],
        "norm_eps": 1e-5,
        "num_attention_heads": DIT_HEADS,
        "num_layers": DIT_LAYERS,
        "ref_in_channels": DIT_REF_CHANNELS,
        "rope_theta": 5_000_000,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("unsupported Ideogram 4.6 transformer configuration")


def validate_text_config(config: dict) -> None:
    text = config.get("text_config", {})
    expected = {
        "hidden_size": TEXT_EMBED,
        "num_hidden_layers": TEXT_LAYERS,
        "num_attention_heads": TEXT_HEADS,
        "num_key_value_heads": TEXT_KV_HEADS,
        "head_dim": TEXT_HEAD_DIM,
        "intermediate_size": TEXT_FFN,
        "vocab_size": TEXT_VOCAB,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "hidden_act": "silu",
    }
    if any(text.get(key) != value for key, value in expected.items()):
        raise ValueError("expected the released Qwen3-VL-8B text encoder")
    rope = text.get("rope_parameters", {})
    if (
        rope.get("rope_theta") != 5_000_000
        or rope.get("mrope_interleaved") is not True
        or rope.get("mrope_section") != [24, 20, 20]
        or rope.get("rope_type") != "default"
    ):
        raise ValueError("unsupported Qwen3-VL-8B rotary configuration")


def validate_vae_config(config: dict) -> None:
    expected = {
        "_class_name": "AutoencoderKLFlux2",
        "act_fn": "silu",
        "block_out_channels": [128, 256, 512, 512],
        "layers_per_block": 2,
        "latent_channels": 32,
        "mid_block_add_attention": True,
        "norm_num_groups": 32,
        "out_channels": 3,
        "patch_size": [2, 2],
        "use_post_quant_conv": True,
        "use_quant_conv": True,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("expected the released 32-channel Flux2 VAE")


class ShardedReader:
    def __init__(self, root: Path) -> None:
        index = json.loads(
            (root / "diffusion_pytorch_model.safetensors.index.json").read_text(
                encoding="utf-8"
            )
        )
        weight_map = index["weight_map"]
        self.files = {}
        self.lookup = {}
        for shard in sorted(set(weight_map.values())):
            opened = open_safetensors(root / shard)
            self.files[shard] = opened
            for name in opened.header:
                if name != "__metadata__":
                    self.lookup[name] = shard

    def header(self) -> dict[str, dict]:
        result = {}
        for shard, opened in self.files.items():
            for name, info in opened.header.items():
                if name != "__metadata__":
                    if name in result:
                        raise ValueError(f"duplicate tensor {name}")
                    result[name] = info
        return result

    def chunks(self, name: str) -> Iterator[bytes]:
        shard = self.lookup[name]
        opened = self.files[shard]
        info = opened.header[name]
        start, end = info["data_offsets"]
        with opened.path.open("rb") as stream:
            stream.seek(opened.data_offset + start)
            remaining = end - start
            while remaining:
                block = stream.read(min(remaining, 4 << 20))
                if not block:
                    raise ValueError(f"truncated tensor {name}")
                remaining -= len(block)
                yield block


def _copy_tensor(
    writer: GgufWriter,
    source,
    source_name: str,
    target_name: str,
    *,
    dims: tuple[int, ...] | None = None,
    kind: int | None = None,
    payload_size: int | None = None,
) -> None:
    header = source.header() if callable(getattr(source, "header", None)) else source.header
    info = header[source_name]
    dtype = info["dtype"]
    if dtype not in ("BF16", "F32"):
        raise ValueError(f"{source_name}: unsupported dtype {dtype}")
    default_kind = GGML_BF16 if dtype == "BF16" else GGML_F32
    target_kind = default_kind if kind is None else kind
    if dims is None:
        dims = tuple(info["shape"][::-1])
    if payload_size is None:
        payload_size = info["data_offsets"][1] - info["data_offsets"][0]

    def chunks() -> Iterator[bytes]:
        if hasattr(source, "chunks"):
            yield from source.chunks(source_name)
            return
        start, end = info["data_offsets"]
        with source.path.open("rb") as stream:
            stream.seek(source.data_offset + start)
            remaining = end - start
            while remaining:
                block = stream.read(min(remaining, 4 << 20))
                if not block:
                    raise ValueError(f"truncated tensor {source_name}")
                remaining -= len(block)
                yield block

    writer.add_tensor_chunks(
        target_name, target_kind, dims, payload_size, chunks
    )


def _copy_fused_qkv(
    writer: GgufWriter,
    source: ShardedReader,
    prefix: str,
    target_name: str,
) -> None:
    parts = [f"{prefix}.attention.to_{part}.weight" for part in ("q", "k", "v")]
    headers = [source.header()[name] for name in parts]
    if len({(h["dtype"], tuple(h["shape"])) for h in headers}) != 1:
        raise ValueError(f"{prefix}: Q/K/V projections disagree")
    dtype = headers[0]["dtype"]
    if dtype not in ("BF16", "F32"):
        raise ValueError(f"{prefix}: unsupported QKV dtype {dtype}")
    out_channels, in_channels = headers[0]["shape"]
    if out_channels != DIT_EMBED or in_channels != DIT_EMBED:
        raise ValueError(f"{prefix}: unexpected QKV shape")
    element_bytes = 2 if dtype == "BF16" else 4
    payload_size = 3 * out_channels * in_channels * element_bytes

    def chunks() -> Iterator[bytes]:
        for name in parts:
            yield from source.chunks(name)

    writer.add_tensor_chunks(
        target_name,
        GGML_BF16 if dtype == "BF16" else GGML_F32,
        (in_channels, 3 * out_channels),
        payload_size,
        chunks,
    )


def _validate_dit_inventory(actual: dict[str, tuple[int, ...]]) -> None:
    expected = _dit_shapes()
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        wrong = sorted(
            name for name in set(expected) & set(actual) if actual[name] != expected[name]
        )
        raise ValueError(
            "Ideogram 4.6 DiT tensor inventory mismatch: "
            f"missing={missing[:4]} extra={extra[:4]} wrong_shapes={wrong[:4]}"
        )


def convert_dit(root: Path, out: Path) -> None:
    validate_dit_config(json.loads((root / "config.json").read_text(encoding="utf-8")))
    source = ShardedReader(root)
    headers = source.header()
    actual = {
        name: tuple(info["shape"])
        for name, info in headers.items()
    }
    _validate_dit_inventory(actual)
    if any(info["dtype"] != "BF16" for info in headers.values()):
        raise ValueError("expected the released BF16 Ideogram 4.6 transformer")

    writer = GgufWriter(out)
    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", "Ideogram 4.6 dev")
    for key, value in {
        "embedding_length": DIT_EMBED,
        "block_count": DIT_LAYERS,
        "attention.head_count": DIT_HEADS,
        "attention.key_length": DIT_HEAD_DIM,
        "attention.value_length": DIT_HEAD_DIM,
        "feed_forward_length": DIT_FFN,
        "adaln_length": DIT_ADALN,
        "in_channels": DIT_IN_CHANNELS,
        "ref_in_channels": DIT_REF_CHANNELS,
        "llm_features_dim": DIT_LLM_FEATURES,
        "rope.freq_base": 5_000_000.0,
        "rope.dimension_sections": [24, 20, 20],
        "attention.layer_norm_rms_epsilon": 1e-5,
        "final_norm_epsilon": 1e-6,
        "qwen_taps": list(QWEN_TAPS),
    }.items():
        writer.add_meta(f"{ARCH}.{key}", value)

    top = sorted(
        name for name in headers if not name.startswith("layers.")
    )
    for name in top:
        _copy_tensor(writer, source, name, name)
    for layer in range(DIT_LAYERS):
        prefix = f"layers.{layer}"
        _copy_fused_qkv(writer, source, prefix, f"{prefix}.attention.qkv.weight")
        for suffix in (
            "adaln_modulation.bias",
            "adaln_modulation.weight",
            "attention.norm_k.weight",
            "attention.norm_q.weight",
            "attention_norm1.weight",
            "attention_norm2.weight",
            "feed_forward.w1.weight",
            "feed_forward.w2.weight",
            "feed_forward.w3.weight",
            "ffn_norm1.weight",
            "ffn_norm2.weight",
        ):
            name = f"{prefix}.{suffix}"
            _copy_tensor(writer, source, name, name)
        _copy_tensor(
            writer,
            source,
            f"{prefix}.attention.to_out.0.weight",
            f"{prefix}.attention.o.weight",
        )
    writer.write()


def text_tensor_name(source_name: str) -> str | None:
    prefix = "language_model."
    if not source_name.startswith(prefix):
        return None
    name = source_name[len(prefix):]
    if name == "embed_tokens.weight":
        return "token_embd.weight"
    if name == "norm.weight":
        return "output_norm.weight"
    _, layer, suffix = name.split(".", 2)
    mapped = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    if suffix not in mapped:
        raise ValueError(f"unrecognized text tensor {source_name}")
    return f"blk.{int(layer)}.{mapped[suffix]}"


def add_tokenizer(writer: GgufWriter, root: Path) -> None:
    tok = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
    if tok["model"]["type"] != "BPE" or tok["normalizer"] != {"type": "NFC"}:
        raise ValueError("expected Qwen BPE with NFC normalization")
    merges = []
    for rule in tok["model"]["merges"]:
        if isinstance(rule, str):
            parts = rule.split(" ")
        elif (
            isinstance(rule, list)
            and len(rule) == 2
            and all(isinstance(part, str) for part in rule)
        ):
            parts = rule
        else:
            parts = []
        if len(parts) != 2:
            raise ValueError("expected the released BPE merge rules")
        merges.append(f"{parts[0]} {parts[1]}")
    tokens, types = [f"<|reserved_{i}|>" for i in range(TEXT_VOCAB)], [5] * TEXT_VOCAB
    for piece, index in tok["model"]["vocab"].items():
        if not isinstance(index, int) or not 0 <= index < len(tokens):
            raise ValueError("tokenizer id out of range")
        tokens[index], types[index] = piece, 1
    for entry in tok["added_tokens"]:
        if not isinstance(entry["id"], int) or not 0 <= entry["id"] < len(tokens):
            raise ValueError("added token id out of range")
        tokens[entry["id"]] = entry["content"]
        types[entry["id"]] = 3 if entry["special"] else 4
    for key, value in {
        "model": "gpt2",
        "pre": "qwen2",
        "tokens": tokens,
        "token_type": types,
        "merges": merges,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "padding_token_id": 151643,
        "add_bos_token": False,
        "add_eos_token": False,
        "normalizer.nfc": True,
    }.items():
        writer.add_meta("tokenizer.ggml." + key, value)


def convert_text(root: Path, out: Path) -> None:
    validate_text_config(
        json.loads((root / "text_encoder" / "config.json").read_text(encoding="utf-8"))
    )
    source = open_safetensors(root / "text_encoder" / "model.safetensors")
    actual = {}
    selected = {}
    for source_name, info in source.header.items():
        if source_name == "__metadata__":
            continue
        target = text_tensor_name(source_name)
        if target is None:
            continue
        if target in actual or info["dtype"] != "BF16":
            raise ValueError(f"duplicate or non-BF16 text tensor {source_name}")
        actual[target] = tuple(info["shape"])
        selected[target] = source_name
    expected = _text_shapes()
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        wrong = sorted(
            name for name in set(expected) & set(actual) if actual[name] != expected[name]
        )
        raise ValueError(
            "Qwen3-VL-8B text tensor inventory mismatch: "
            f"missing={missing[:4]} extra={extra[:4]} wrong_shapes={wrong[:4]}"
        )

    writer = GgufWriter(out)
    writer.add_meta("general.architecture", "qwen3vl")
    writer.add_meta("general.name", "Qwen3-VL-8B Ideogram 4.6 text encoder")
    for key, value in {
        "embedding_length": TEXT_EMBED,
        "block_count": TEXT_LAYERS,
        "context_length": 262144,
        "attention.head_count": TEXT_HEADS,
        "attention.head_count_kv": TEXT_KV_HEADS,
        "attention.key_length": TEXT_HEAD_DIM,
        "attention.value_length": TEXT_HEAD_DIM,
        "feed_forward_length": TEXT_FFN,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.freq_base": 5_000_000.0,
        "rope.dimension_count": TEXT_HEAD_DIM,
        "rope.dimension_sections": [24, 20, 20, 0],
        "n_deepstack_layers": 0,
        "vocab_size": TEXT_VOCAB,
    }.items():
        writer.add_meta(f"qwen3vl.{key}", value)
    add_tokenizer(writer, root / "tokenizer")
    for target in sorted(expected):
        _copy_tensor(writer, source, selected[target], target)
    writer.write()


def _rewrite_vae_key(key: str) -> str | None:
    if key in ("bn.running_mean", "bn.running_var"):
        return key
    if key.startswith("quant_conv."):
        return key.replace("quant_conv.", "encoder.quant_conv.", 1)
    if key.startswith("post_quant_conv."):
        return key
    if key.startswith("encoder.conv_norm_out."):
        return key.replace("encoder.conv_norm_out.", "encoder.norm_out.", 1)
    if key.startswith("decoder.conv_norm_out."):
        return key.replace("decoder.conv_norm_out.", "decoder.norm_out.", 1)

    match = re.match(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)$", key)
    if match:
        side, index, rest = match.groups()
        rest = rest.replace("conv_shortcut", "nin_shortcut")
        return f"{side}.mid.block_{int(index) + 1}.{rest}"
    match = re.match(r"^(encoder|decoder)\.mid_block\.attentions\.0\.(.+)$", key)
    if match:
        side, rest = match.groups()
        rest = (
            rest.replace("group_norm.", "norm.")
            .replace("to_q.", "q.")
            .replace("to_k.", "k.")
            .replace("to_v.", "v.")
            .replace("to_out.0.", "proj_out.")
        )
        return f"{side}.mid.attn_1.{rest}"

    match = re.match(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", key)
    if match:
        level, index, rest = match.groups()
        rest = rest.replace("conv_shortcut", "nin_shortcut")
        return f"encoder.down.{level}.block.{index}.{rest}"
    match = re.match(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)$", key)
    if match:
        level, rest = match.groups()
        return f"encoder.down.{level}.downsample.conv.{rest}"
    match = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", key)
    if match:
        block, index, rest = match.groups()
        rest = rest.replace("conv_shortcut", "nin_shortcut")
        return f"decoder.up.{3 - int(block)}.block.{index}.{rest}"
    match = re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)$", key)
    if match:
        block, rest = match.groups()
        return f"decoder.up.{3 - int(block)}.upsample.conv.{rest}"
    if key.startswith(
        ("encoder.conv_in.", "encoder.conv_out.", "decoder.conv_in.", "decoder.conv_out.")
    ):
        return key
    return None


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    widened = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return widened.view(np.float32)


def _round_f16(values: np.ndarray) -> np.ndarray:
    """Round BF16 conv weights to F16; only sub-F16 underflow is accepted."""
    with np.errstate(over="ignore", invalid="ignore"):
        halves = values.astype("<f2")
    roundtrip = halves.astype(np.float32)
    if not np.isfinite(roundtrip).all():
        raise ValueError("BF16 VAE convolution weight overflows F16")
    if float(np.max(np.abs(roundtrip - values))) > 1e-4:
        raise ValueError("BF16 VAE convolution weight loses too much precision in F16")
    return halves


def convert_vae(root: Path, out: Path) -> None:
    validate_vae_config(json.loads((root / "config.json").read_text(encoding="utf-8")))
    source = open_safetensors(root / "diffusion_pytorch_model.safetensors")
    expected = _vae_shapes()
    converted = {}
    for source_name, info in source.header.items():
        if source_name in ("__metadata__", "bn.num_batches_tracked"):
            continue
        target = _rewrite_vae_key(source_name)
        if target is None:
            raise ValueError(f"unrecognized VAE tensor {source_name}")
        shape = tuple(info["shape"])
        if info["dtype"] == "BF16" and len(shape) == 2:
            shape = shape + (1, 1)
        if target in converted:
            raise ValueError(f"duplicate VAE tensor {target}")
        converted[target] = (source_name, shape, info["dtype"])
    actual = {name: shape for name, (_, shape, _) in converted.items()}
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        wrong = sorted(
            name for name in set(expected) & set(actual) if actual[name] != expected[name]
        )
        raise ValueError(
            "Flux2 VAE tensor inventory mismatch: "
            f"missing={missing[:4]} extra={extra[:4]} wrong_shapes={wrong[:4]}"
        )

    writer = GgufWriter(out)
    writer.add_meta("general.architecture", VAE_ARCH)
    writer.add_meta("general.name", "Ideogram 4.6 Flux2 VAE")
    for target in sorted(expected):
        source_name, shape, dtype = converted[target]
        if dtype not in ("BF16", "F32"):
            raise ValueError(f"{source_name}: unsupported dtype {dtype}")
        info = source.header[source_name]
        start, end = info["data_offsets"]
        with source.path.open("rb") as stream:
            stream.seek(source.data_offset + start)
            raw = stream.read(end - start)
        values = _bf16_to_f32(raw) if dtype == "BF16" else np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError(f"{source_name}: non-finite weight")
        if len(shape) == 4:
            payload = _round_f16(values).tobytes()
            kind = GGML_F16
        else:
            payload = values.astype("<f4").tobytes()
            kind = GGML_F32
        writer.add_tensor(target, kind, tuple(shape[::-1]), payload)
    writer.write()


def _convert_component(
    convert, root: Path, final: Path, quant: str, *, keep: tuple[str, ...] = ()
) -> None:
    if quant == "bf16":
        convert(root, final)
        return
    temporary = final.with_name(final.name + ".tmp-bf16.gguf")
    if temporary.exists():
        raise FileExistsError(temporary)
    convert(root, temporary)
    try:
        quantize_gguf(temporary, final, target_format=quant, keep=keep)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--quant",
        choices=("bf16", "q8_0", "q4_k"),
        default="bf16",
        help="DiT and text encoder export precision (default: bf16)",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    components = (
        (
            "dit",
            convert_dit,
            args.model_dir / "transformer",
            args.output_dir / f"ideogram46-dit-{args.quant}.gguf",
        ),
        (
            "text",
            convert_text,
            args.model_dir,
            args.output_dir / f"ideogram46-text-{args.quant}.gguf",
        ),
        (
            "vae",
            convert_vae,
            args.model_dir / "vae",
            args.output_dir / "ideogram46-vae.gguf",
        ),
    )
    for name, convert, root, path in components:
        if path.exists():
            raise FileExistsError(path)
        print(f"Converting {name} -> {path}", flush=True)
        if name == "vae":
            convert(root, path)
        else:
            _convert_component(
                convert,
                root,
                path,
                args.quant,
                keep=(
                    "embed_image_indicator.weight",
                    "reference_latent_indicator.weight",
                )
                if name == "dit"
                else (),
            )


if __name__ == "__main__":
    main()
