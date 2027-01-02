use super::{
    TEXT_FFN, TEXT_HEADS, TEXT_HEAD_DIM, TEXT_HIDDEN, TEXT_KV_HEADS, TEXT_LAYERS, TEXT_TAPS,
    TEXT_VOCAB,
};
use crate::core::tensor::{require_tensor_data, require_tensor_meta, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::qwen3::{Qwen3Config, Qwen3Model, Qwen3Rope};
use std::sync::Arc;

pub(crate) struct Ideogram46TextEncoder {
    model: Qwen3Model,
}

impl Ideogram46TextEncoder {
    pub(crate) fn load(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        validate_text_source(source.as_ref())?;
        let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
            source.metadata(key).cloned()
        })?);
        if tokenizer.vocab_size() != TEXT_VOCAB
            || tokenizer.token_id("<|endoftext|>") != Some(151643)
            || tokenizer.token_id("<|im_start|>") != Some(151644)
            || tokenizer.token_id("<|im_end|>") != Some(151645)
        {
            return Err("Ideogram 4.6 requires the released Qwen3-VL-8B tokenizer".into());
        }
        let model = Qwen3Model::from_source(source, tokenizer, pool)?;
        Ok(Self { model })
    }

    pub(crate) fn tokenize(&self, prompt: &str, has_references: bool) -> Result<Vec<u32>, String> {
        prompt_ids(self.model.tokenizer(), prompt, has_references)
    }

    pub(crate) fn encode_ids(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let positions: Vec<[usize; 4]> = (0..ids.len())
            .map(|index| [index, index, index, index])
            .collect();
        let mask = vec![true; ids.len()];
        let raw = self
            .model
            .text_encode_hidden_layers(&ids, &positions, &mask, &TEXT_TAPS)?;
        let features = interleave_taps(&raw, ids.len())?;
        if features.len() != ids.len() * TEXT_HIDDEN * TEXT_TAPS.len()
            || features.iter().any(|value| !value.is_finite())
        {
            return Err("Ideogram 4.6 text encoder returned invalid hidden features".into());
        }
        #[cfg(feature = "parity-trace")]
        {
            crate::parity_trace::report(crate::parity_trace::token_ids(
                "ideogram46.text.tokens",
                &ids,
            ));
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "ideogram46.text.features",
                None,
                &[ids.len(), TEXT_HIDDEN * TEXT_TAPS.len()],
                &features,
            ));
        }
        Ok(features)
    }
}

/// Transform the extractor's `[token][tap][hidden]` output into the released
/// pipeline's `[token][hidden][tap]` layout (tap fastest).
pub(crate) fn interleave_taps(raw: &[f32], tokens: usize) -> Result<Vec<f32>, String> {
    let taps = TEXT_TAPS.len();
    let expected = tokens
        .checked_mul(taps)
        .and_then(|count| count.checked_mul(TEXT_HIDDEN))
        .ok_or("Ideogram 4.6 text feature size overflow")?;
    if raw.len() != expected {
        return Err("Invalid Ideogram 4.6 text feature length".into());
    }
    let mut features = vec![0.0f32; expected];
    for token in 0..tokens {
        let base = token * taps * TEXT_HIDDEN;
        for tap in 0..taps {
            for hidden in 0..TEXT_HIDDEN {
                features[base + hidden * taps + tap] = raw[base + tap * TEXT_HIDDEN + hidden];
            }
        }
    }
    Ok(features)
}

pub(crate) fn prompt_ids(
    tokenizer: &BPETokenizer,
    prompt: &str,
    has_references: bool,
) -> Result<Vec<u32>, String> {
    let mut rendered = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
    if !has_references {
        rendered.push_str("<|im_start|>assistant\n");
    }
    let ids = tokenizer.encode(
        &rendered,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    if ids.is_empty() {
        return Err("Ideogram 4.6 prompt produced no tokens".into());
    }
    if ids.len() > super::MAX_TEXT_TOKENS {
        return Err(format!(
            "Ideogram 4.6 prompt has {} tokens, exceeds max_text_tokens={}",
            ids.len(),
            super::MAX_TEXT_TOKENS
        ));
    }
    Ok(ids)
}

pub(crate) fn validate_text_source(source: &dyn TensorSource) -> Result<(), String> {
    for name in ["output.weight", "cls.output.weight"] {
        if source.tensor_info(name).is_some() {
            return Err(format!("Unexpected Ideogram 4.6 text tensor: {name}"));
        }
    }
    let matrix_types = [
        GGMLType::BF16,
        GGMLType::F16,
        GGMLType::F32,
        GGMLType::Q8_0,
        GGMLType::Q4K,
    ];
    let vector_types = [GGMLType::BF16, GGMLType::F32];
    let require = |name: &str, dims: &[u64], types: &[GGMLType]| -> Result<(), String> {
        require_tensor_meta(source, name, dims, types)?;
        require_tensor_data(source, name)
    };
    require(
        "token_embd.weight",
        &[TEXT_HIDDEN as u64, TEXT_VOCAB as u64],
        &matrix_types,
    )?;
    require("output_norm.weight", &[TEXT_HIDDEN as u64], &vector_types)?;
    for layer in 0..TEXT_LAYERS {
        let prefix = format!("blk.{layer}");
        for (suffix, dims, types) in [
            (
                "attn_norm.weight",
                vec![TEXT_HIDDEN as u64],
                &vector_types[..],
            ),
            (
                "ffn_norm.weight",
                vec![TEXT_HIDDEN as u64],
                &vector_types[..],
            ),
            (
                "attn_q_norm.weight",
                vec![TEXT_HEAD_DIM as u64],
                &vector_types[..],
            ),
            (
                "attn_k_norm.weight",
                vec![TEXT_HEAD_DIM as u64],
                &vector_types[..],
            ),
            (
                "attn_q.weight",
                vec![TEXT_HIDDEN as u64, (TEXT_HEADS * TEXT_HEAD_DIM) as u64],
                &matrix_types[..],
            ),
            (
                "attn_k.weight",
                vec![TEXT_HIDDEN as u64, (TEXT_KV_HEADS * TEXT_HEAD_DIM) as u64],
                &matrix_types[..],
            ),
            (
                "attn_v.weight",
                vec![TEXT_HIDDEN as u64, (TEXT_KV_HEADS * TEXT_HEAD_DIM) as u64],
                &matrix_types[..],
            ),
            (
                "attn_output.weight",
                vec![(TEXT_HEADS * TEXT_HEAD_DIM) as u64, TEXT_HIDDEN as u64],
                &matrix_types[..],
            ),
            (
                "ffn_gate.weight",
                vec![TEXT_HIDDEN as u64, TEXT_FFN as u64],
                &matrix_types[..],
            ),
            (
                "ffn_up.weight",
                vec![TEXT_HIDDEN as u64, TEXT_FFN as u64],
                &matrix_types[..],
            ),
            (
                "ffn_down.weight",
                vec![TEXT_FFN as u64, TEXT_HIDDEN as u64],
                &matrix_types[..],
            ),
        ] {
            require(&format!("{prefix}.{suffix}"), &dims, types)?;
        }
    }
    let config = Qwen3Config::from_source(source)?;
    if config.architecture != "qwen3vl"
        || config.n_embd != TEXT_HIDDEN
        || config.n_layer != TEXT_LAYERS
        || config.n_head != TEXT_HEADS
        || config.n_head_kv != TEXT_KV_HEADS
        || config.n_embd_head_k != TEXT_HEAD_DIM
        || config.n_embd_head_v != TEXT_HEAD_DIM
        || config.n_ff != TEXT_FFN
        || config.vocab != TEXT_VOCAB
        || config.n_ctx != 262_144
        || config.eps != 1e-6
        || config.freq_base != 5_000_000.0
        || !config.has_qk_norm
        || config.has_qkv_bias
        || config.n_deepstack_layers != 0
        || config.moe.is_some()
        || config.rope
            != (Qwen3Rope::Interleaved {
                sections: [24, 20, 20, 0],
                n_dims: 128,
            })
    {
        return Err("Ideogram 4.6 requires the released Qwen3-VL-8B text configuration".into());
    }
    if !matches!(
        source.metadata("tokenizer.ggml.normalizer.nfc"),
        Some(crate::core::tensor::MetaValue::Bool(true))
    ) {
        return Err("Ideogram 4.6 requires the NFC-normalized Qwen tokenizer".into());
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
            (key == "tokenizer.ggml.normalizer.nfc")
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
    fn text_contract_rejects_missing_tensors_before_loading() {
        let error = validate_text_source(&MetadataOnly(None)).unwrap_err();
        assert!(error.contains("token_embd.weight"), "{error}");
    }

    #[test]
    fn text_features_use_the_official_hidden_then_tap_order() {
        let tokens = 2;
        let taps = TEXT_TAPS.len();
        let raw: Vec<f32> = (0..tokens * taps * TEXT_HIDDEN)
            .map(|index| index as f32)
            .collect();
        let features = interleave_taps(&raw, tokens).unwrap();
        let tap = 5;
        let hidden = 7;
        assert_eq!(
            features[(taps * TEXT_HIDDEN) + hidden * taps + tap],
            raw[(taps + tap) * TEXT_HIDDEN + hidden]
        );
        assert!(interleave_taps(&raw[..raw.len() - 1], tokens).is_err());
    }

    #[test]
    #[ignore = "requires the converted tokenizer from the real released package"]
    fn released_tokenizer_matches_transformers_fixtures() {
        let path = std::env::var("RMI_IDEOGRAM46_TEXT").unwrap();
        let source = crate::core::loader::GGUFLoader::from_file(&path).unwrap();
        let tokenizer =
            BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tools/oracle/ideogram46/tokenizer-fixtures.json"
        ))
        .unwrap();
        for fixture in fixtures.as_array().unwrap() {
            let prompt = fixture["prompt"].as_str().unwrap();
            let has_references = fixture["has_references"].as_bool().unwrap();
            let expected: Vec<u32> = fixture["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                prompt_ids(&tokenizer, prompt, has_references).unwrap(),
                expected,
                "{prompt} (has_references={has_references})"
            );
        }
    }
}
