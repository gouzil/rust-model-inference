from pathlib import Path

import pytest

from tools.converter.ideogram46 import convert_ideogram46 as convert


def test_dit_inventory_has_the_released_tensor_count():
    shapes = convert._dit_shapes()
    assert len(shapes) == 529
    assert shapes["layers.0.attention.to_q.weight"] == (4608, 4608)
    assert shapes["llm_cond_proj.weight"] == (4608, 53248)


def test_text_inventory_has_only_the_language_model_tensors():
    shapes = convert._text_shapes()
    assert len(shapes) == 398
    assert shapes["token_embd.weight"] == (151936, 4096)
    assert shapes["blk.35.ffn_down.weight"] == (4096, 12288)


def test_vae_inventory_matches_the_flux2_layout():
    shapes = convert._vae_shapes()
    assert len(shapes) == 250
    assert shapes["encoder.quant_conv.weight"] == (64, 64, 1, 1)
    assert shapes["post_quant_conv.weight"] == (32, 32, 1, 1)
    assert shapes["decoder.up.0.block.0.conv1.weight"] == (128, 256, 3, 3)


def test_text_tensor_names_cover_both_embedding_and_transformer_keys():
    assert convert.text_tensor_name("language_model.embed_tokens.weight") == "token_embd.weight"
    assert (
        convert.text_tensor_name("language_model.layers.7.self_attn.q_norm.weight")
        == "blk.7.attn_q_norm.weight"
    )
    assert convert.text_tensor_name("visual.blocks.0.attn.qkv.weight") is None
    with pytest.raises(ValueError, match="unrecognized"):
        convert.text_tensor_name("language_model.layers.0.bogus.weight")


def test_vae_keys_are_rewritten_to_the_loader_layout():
    assert convert._rewrite_vae_key("quant_conv.weight") == "encoder.quant_conv.weight"
    assert convert._rewrite_vae_key("post_quant_conv.weight") == "post_quant_conv.weight"
    assert (
        convert._rewrite_vae_key("encoder.down_blocks.1.resnets.0.conv_shortcut.weight")
        == "encoder.down.1.block.0.nin_shortcut.weight"
    )
    assert (
        convert._rewrite_vae_key("decoder.up_blocks.0.resnets.2.conv1.weight")
        == "decoder.up.3.block.2.conv1.weight"
    )
    assert (
        convert._rewrite_vae_key("decoder.mid_block.attentions.0.to_out.0.weight")
        == "decoder.mid.attn_1.proj_out.weight"
    )
    assert convert._rewrite_vae_key("unknown.weight") is None


def test_f16_rounding_accepts_underflow_and_rejects_overflow():
    import numpy as np

    values = np.array([1.0, 0.5], dtype=np.float32)
    assert convert._round_f16(values).astype(np.float32).tolist() == [1.0, 0.5]
    tiny = np.array([1e-9], dtype=np.float32)
    assert convert._round_f16(tiny).astype(np.float32).tolist() == [0.0]
    with pytest.raises(ValueError, match="overflow"):
        convert._round_f16(np.array([1e6], dtype=np.float32))


def test_invalid_configs_are_rejected():
    with pytest.raises(ValueError, match="transformer configuration"):
        convert.validate_dit_config({"num_layers": 1})
    with pytest.raises(ValueError, match="Qwen3-VL-8B"):
        convert.validate_text_config({"text_config": {"hidden_size": 1}})
    with pytest.raises(ValueError, match="Flux2 VAE"):
        convert.validate_vae_config({"_class_name": "wrong"})
