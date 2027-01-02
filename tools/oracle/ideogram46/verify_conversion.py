"""Validate converted Ideogram 4.6 GGUFs: metadata, inventory, shapes and types."""
import argparse
import json
from pathlib import Path

from tools.converter.ideogram46 import convert_ideogram46 as convert
from tools.converter.utils.gguf import _read_gguf

if not __debug__:
    raise RuntimeError("Ideogram 4.6 verification requires assertions")

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30
GGML_Q4K = 12


def dit_gguf_shapes():
    shapes = {}
    for name, shape in convert._dit_shapes().items():
        if name.endswith((".attention.to_q.weight", ".attention.to_k.weight")):
            continue
        if name.endswith(".attention.to_v.weight"):
            base = name[: -len("to_v.weight")]
            shapes[base + "qkv.weight"] = (shape[1], 3 * shape[0])
        elif name.endswith(".attention.to_out.0.weight"):
            base = name[: -len("to_out.0.weight")]
            shapes[base + "o.weight"] = tuple(shape[::-1])
        else:
            shapes[name] = tuple(shape[::-1])
    return shapes


def text_gguf_shapes():
    return {name: tuple(shape[::-1]) for name, shape in convert._text_shapes().items()}


def vae_gguf_shapes():
    return {name: tuple(shape[::-1]) for name, shape in convert._vae_shapes().items()}


def check(metadata, directory, expected_shapes, *, arch, matrix_type, matrix_skip=(), vector_type):
    assert metadata.get("general.architecture") == arch, (arch, metadata.get("general.architecture"))
    assert set(directory) == set(expected_shapes), (
        sorted(set(directory) - set(expected_shapes))[:4],
        sorted(set(expected_shapes) - set(directory))[:4],
    )
    for name, shape in expected_shapes.items():
        kind, dims, length, _ = directory[name]
        assert tuple(dims) == shape, (name, dims, shape)
        matrix = len(shape) >= 2 and not name.endswith(".bias") and name not in matrix_skip
        expected_kind = matrix_type if matrix else vector_type
        assert kind == expected_kind, (name, kind, expected_kind)


def verify(output: Path):
    report = {}
    dit_meta, dit_dir = _read_gguf(output / "ideogram46-dit-bf16.gguf")
    dit_shapes = dit_gguf_shapes()
    assert len(dit_shapes) == 461
    check(
        dit_meta, dit_dir, dit_shapes,
        arch="ideogram46", matrix_type=GGML_BF16, vector_type=GGML_BF16,
    )
    for key, expected in {
        "embedding_length": 4608, "block_count": 34, "attention.head_count": 18,
        "attention.key_length": 256, "attention.value_length": 256,
        "feed_forward_length": 12288, "adaln_length": 512, "in_channels": 128,
        "ref_in_channels": 512, "llm_features_dim": 53248,
        "rope.freq_base": 5000000.0, "rope.dimension_sections": [24, 20, 20],
        "attention.layer_norm_rms_epsilon": 1e-5, "final_norm_epsilon": 1e-6,
    }.items():
        actual = dit_meta.get("ideogram46." + key)
        assert actual == expected, (key, actual, expected)
    report["dit-bf16"] = dict(tensors=len(dit_dir), matrices=212, vectors=249)

    indicators = ("embed_image_indicator.weight", "reference_latent_indicator.weight")
    for quant, kind in (("q8_0", GGML_Q8_0), ("q4_k", GGML_Q4K)):
        meta, directory = _read_gguf(output / f"ideogram46-dit-{quant}.gguf")
        # input_proj's contiguous width is 128: block-aligned for Q8_0, below
        # the 256-wide Q4_K super-block, so the quantizer keeps it BF16.
        keep = indicators + (("input_proj.weight",) if quant == "q4_k" else ())
        check(
            meta, directory, dit_shapes, arch="ideogram46", matrix_type=kind,
            matrix_skip=keep, vector_type=GGML_BF16,
        )
        for name in keep:
            assert directory[name][0] == GGML_BF16, name
        quantized = 212 - (1 if quant == "q4_k" else 0)
        report[f"dit-{quant}"] = dict(
            tensors=len(directory), matrices=quantized, kept=len(directory) - quantized
        )

    text_meta, text_dir = _read_gguf(output / "ideogram46-text-bf16.gguf")
    text_shapes = text_gguf_shapes()
    assert len(text_shapes) == 398
    check(
        text_meta, text_dir, text_shapes,
        arch="qwen3vl", matrix_type=GGML_BF16, vector_type=GGML_BF16,
    )
    assert text_meta.get("qwen3vl.rope.dimension_sections") == [24, 20, 20, 0]
    assert text_meta.get("qwen3vl.context_length") == 262144
    assert text_meta.get("tokenizer.ggml.normalizer.nfc") is True
    tokens = text_meta["tokenizer.ggml.tokens"]
    merges = text_meta["tokenizer.ggml.merges"]
    assert len(tokens) == 151936 and len(merges) == 151387
    assert tokens[151643] == "<|endoftext|>" and tokens[151644] == "<|im_start|>"
    assert tokens[151645] == "<|im_end|>"
    report["text-bf16"] = dict(tensors=len(text_dir), matrices=253, vectors=145)

    for quant, kind in (("q8_0", GGML_Q8_0), ("q4_k", GGML_Q4K)):
        meta, directory = _read_gguf(output / f"ideogram46-text-{quant}.gguf")
        check(
            meta, directory, text_shapes, arch="qwen3vl", matrix_type=kind,
            vector_type=GGML_BF16,
        )
        report[f"text-{quant}"] = dict(tensors=len(directory), matrices=253, vectors=145)

    vae_meta, vae_dir = _read_gguf(output / "ideogram46-vae.gguf")
    vae_shapes = vae_gguf_shapes()
    assert len(vae_shapes) == 250
    assert vae_meta.get("general.architecture") == "ideogram46_vae"
    assert set(vae_dir) == set(vae_shapes)
    f16 = f32 = 0
    for name, shape in vae_shapes.items():
        kind, dims, _, _ = vae_dir[name]
        assert tuple(dims) == shape, (name, dims, shape)
        expected = GGML_F16 if len(shape) == 4 else GGML_F32
        assert kind == expected, (name, kind, expected)
        f16 += kind == GGML_F16
        f32 += kind == GGML_F32
    report["vae"] = dict(tensors=len(vae_dir), f16=f16, f32=f32)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(args.output_dir)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", json.dumps(report))


if __name__ == "__main__":
    main()
