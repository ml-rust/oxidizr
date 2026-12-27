//! Conversion from oxidizr's YAML-facing [`OxidizrModelConfig`] to boostr's
//! [`ModelConfig`] (= `boostr::model::config::UniversalConfig`).
//!
//! boostr owns the canonical model-architecture schema; oxidizr's config is a
//! flatter, training-focused shape (Mamba2/3 fields spelled `mamba2_*`/`mamba3_*`,
//! hybrid layers as a single `mamba_layers` list, etc). This module is the one
//! place that bridges the two, so architecture features only need to be taught
//! to boostr once instead of hand-ported into every oxidizr consumer.

use crate::config::{
    OxidizrModelConfig, RopeScalingSpec, SpeechLayoutSpec, GDN_LORA_TARGETS, MLP_LORA_TARGETS,
    SUPPORTED_LORA_TARGETS,
};
use crate::prelude::Result;
use boostr::error::Error;
use boostr::model::config::{
    default_conv_kernel, default_expand, default_load_balance_alpha, default_n_groups,
    default_rms_norm_eps, default_z_loss_alpha, AttentionConfig, HybridConfig, ModelConfig,
    MoeConfig, RopeScalingConfig, SsmConfig,
};

/// `scaling_type` values boostr accepts (`AttentionConfig`/RoPE construction
/// hard-errors on anything else, deep inside model construction). Rejected
/// here instead, at config-conversion time.
const SUPPORTED_ROPE_SCALING_TYPES: [&str; 3] = ["linear", "llama3", "yarn"];

mod gdn;

fn model_error(reason: impl Into<String>) -> Error {
    Error::ModelError {
        reason: reason.into(),
    }
}

/// Layer role derived from `mamba_layers` relative to `num_layers`.
enum LayerShape {
    /// No mamba layers: pure attention.
    AttentionOnly,
    /// Every layer is a mamba layer: pure SSM.
    SsmOnly,
    /// A non-empty strict subset of layers are mamba: hybrid.
    Hybrid,
}

fn layer_shape(mamba_layers: &[usize], num_layers: usize) -> LayerShape {
    if mamba_layers.is_empty() {
        LayerShape::AttentionOnly
    } else if mamba_layers.len() == num_layers {
        LayerShape::SsmOnly
    } else {
        LayerShape::Hybrid
    }
}

/// Validate `mamba_layers`: every index in range, no duplicates.
///
/// Both violations would silently corrupt the `HybridConfig` complement
/// (`attention_layers` = `0..num_layers` minus `mamba_layers`), so they must
/// be caught here rather than left to `HybridConfig::validate`.
fn checked_mamba_layers(cfg: &OxidizrModelConfig) -> Result<Vec<usize>> {
    let Some(layers) = cfg.mamba_layers.as_ref() else {
        return Ok(Vec::new());
    };
    for &layer in layers {
        if layer >= cfg.num_layers {
            return Err(model_error(format!(
                "mamba_layers contains out-of-range index {layer} (num_layers = {})",
                cfg.num_layers
            )));
        }
    }
    let mut sorted = layers.clone();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() != layers.len() {
        return Err(model_error(format!(
            "mamba_layers contains duplicate indices: {layers:?}"
        )));
    }
    Ok(sorted)
}

fn model_type(shape: &LayerShape, mamba3_enabled: bool) -> &'static str {
    match shape {
        LayerShape::AttentionOnly => "llama",
        LayerShape::Hybrid => "hybrid",
        LayerShape::SsmOnly => {
            if mamba3_enabled {
                "mamba3"
            } else {
                "mamba2"
            }
        }
    }
}

fn to_rope_scaling(spec: &RopeScalingSpec) -> RopeScalingConfig {
    RopeScalingConfig {
        scaling_type: spec.scaling_type.clone(),
        factor: spec.factor,
        original_max_position_embeddings: spec.original_max_position_embeddings,
        low_freq_factor: spec.low_freq_factor,
        high_freq_factor: spec.high_freq_factor,
        attention_factor: spec.attention_factor,
        beta_fast: spec.beta_fast,
        beta_slow: spec.beta_slow,
        short_factor: None,
        long_factor: None,
    }
}

/// `speech_layout` must describe exactly the id space the embedding table covers.
///
/// A mismatch means the audio range the loss mask selects and the row count the
/// model allocates disagree, which masks the wrong positions without ever
/// erroring at runtime.
fn validate_speech_layout(cfg: &OxidizrModelConfig) -> Result<()> {
    let Some(spec) = &cfg.speech_layout else {
        return Ok(());
    };
    let layout = spec.layout();
    let total = layout.total_size();
    if total != cfg.vocab_size {
        let fix = match spec {
            SpeechLayoutSpec::Native { .. } => {
                "fix the native vocab (text_vocab_size + control_region_size + codec tokens)"
            }
            // The expressive_tts layout is fixed by that checkpoint, so the
            // vocab_size is the side that is wrong here, never the layout.
            SpeechLayoutSpec::ExpressiveTts => {
                "the expressive_tts layout is fixed by the checkpoint, so vocab_size is what \
                 must change"
            }
        };
        return Err(model_error(format!(
            "speech_layout ({}) covers {total} ids but vocab_size is {}: the audio id \
             range and the embedding table disagree, so audio-only loss masking \
             would score the wrong positions. Set vocab_size to {total}, or {fix}.",
            layout.name(),
            cfg.vocab_size,
        )));
    }
    Ok(())
}

/// Reject a `lora` block this build cannot honor in full.
///
/// Every rejection here is a case that would otherwise produce a model with
/// FEWER adapters than the config asked for, with nothing at runtime to say
/// so: the run would look like LoRA fine-tuning while training nothing (or
/// only part) of what was requested.
fn validate_lora(cfg: &OxidizrModelConfig, shape: &LayerShape) -> Result<()> {
    let Some(lora) = &cfg.lora else {
        return Ok(());
    };
    if lora.rank == 0 {
        return Err(model_error(
            "lora.rank is 0: an adapter of rank 0 has no parameters, so LoRA would \
             train nothing. Set lora.rank to a positive value (typical: 8), or remove \
             the lora block.",
        ));
    }
    if lora.target_modules.is_empty() {
        return Err(model_error(format!(
            "lora.target_modules is empty: no projection would get an adapter, so LoRA \
             would train nothing. List at least one of: {}, or remove the lora block.",
            SUPPORTED_LORA_TARGETS.join(", ")
        )));
    }
    for target in &lora.target_modules {
        if !SUPPORTED_LORA_TARGETS.contains(&target.as_str()) {
            return Err(model_error(format!(
                "lora.target_modules names {target:?}, which carries no adapter. \
                 Supported targets are: {}. Remove {target:?} from lora.target_modules.",
                SUPPORTED_LORA_TARGETS.join(", ")
            )));
        }
    }
    if matches!(shape, LayerShape::SsmOnly) {
        return Err(model_error(
            "lora is set but mamba_layers covers every layer (SsmOnly): there is no \
             attention block to attach an adapter to. Remove the lora block, or leave \
             at least one attention layer.",
        ));
    }
    // MLA replaces the dense q/k/v/o projections with q_a_proj / q_b_proj /
    // kv_a_proj_with_mqa / kv_b_proj, none of which is wrapped, so an
    // attention target under kv_latent_dim would yield no adapter at all. The
    // SwiGLU targets DO reach an MLA model — its FFN is an ordinary MLP, or a
    // MoE whose experts are adapted per projection — so they stay accepted.
    // The GDN targets reach the GDN layers of an MLA hybrid, so they stay
    // accepted too. `gdn::validate_gdn_roles` checks that GDN layers exist.
    if cfg.kv_latent_dim.is_some() {
        if let Some(target) = lora.target_modules.iter().find(|target| {
            !MLP_LORA_TARGETS.contains(&target.as_str())
                && !GDN_LORA_TARGETS.contains(&target.as_str())
        }) {
            return Err(model_error(format!(
                "lora.target_modules names {target:?} while kv_latent_dim is set, which \
                 selects the MLA attention path (q_a_proj / q_b_proj / \
                 kv_a_proj_with_mqa / kv_b_proj). LoRA adapters are wired to the dense \
                 q_proj/k_proj/v_proj/o_proj path only, so no adapter would be created \
                 for {target:?}. Remove {target:?} from lora.target_modules (the \
                 gate_proj/up_proj/down_proj targets and the GDN targets still work), \
                 or remove kv_latent_dim."
            )));
        }
    }
    Ok(())
}

/// Reject attention extras (`rope_scaling`, `sliding_window`, `qk_norm`) that
/// boostr ignores for this model shape.
///
/// Runs before conversion. boostr accepts these fields on every model type,
/// but not every attention path reads them:
/// - `rope_scaling`: the dense attention block (attention-only and hybrid)
///   and MLA (`MlaConfig::from_universal`) read it. An SSM-only model has no
///   attention block to apply it to.
/// - `sliding_window`: only the attention-only path reads it. 0 is boostr's
///   "disabled" sentinel, so it is refused as a value.
/// - `qk_norm`: the dense attention block reads it. MLA has no per-head
///   Q/K norm.
fn validate_attention_extras(cfg: &OxidizrModelConfig, shape: &LayerShape) -> Result<()> {
    if matches!(shape, LayerShape::SsmOnly) {
        if cfg.rope_scaling.is_some() {
            return Err(model_error(
                "rope_scaling is set but mamba_layers covers every layer (SsmOnly): \
                 there is no attention block to apply it to. Remove rope_scaling or \
                 leave at least one attention layer.",
            ));
        }
        if cfg.sliding_window.is_some() {
            return Err(model_error(
                "sliding_window is set but mamba_layers covers every layer (SsmOnly): \
                 there is no attention block to apply it to. Remove sliding_window or \
                 leave at least one attention layer.",
            ));
        }
        if cfg.qk_norm {
            return Err(model_error(
                "qk_norm is set but mamba_layers covers every layer (SsmOnly): \
                 there is no attention block to apply it to. Remove qk_norm or \
                 leave at least one attention layer.",
            ));
        }
        return Ok(());
    }

    if cfg.qk_norm && cfg.kv_latent_dim.is_some() {
        return Err(model_error(
            "qk_norm is set on an MLA model (kv_latent_dim is present): MLA normalizes \
             its compressed latents through q_a_layernorm/kv_a_layernorm, and has no \
             per-head q_norm/k_norm to apply this to, so it would be silently ignored. \
             Remove qk_norm or remove kv_latent_dim to use the dense-attention block.",
        ));
    }

    if cfg.sliding_window.is_some() && matches!(shape, LayerShape::Hybrid) {
        return Err(model_error(
            "sliding_window is set on a hybrid model (mamba_layers is a non-empty \
             strict subset of layers): boostr's hybrid attention path never reads \
             sliding_window, so it would be silently ignored. Remove sliding_window or \
             make this model attention-only (mamba_layers empty).",
        ));
    }

    if let Some(scaling) = &cfg.rope_scaling {
        if !SUPPORTED_ROPE_SCALING_TYPES.contains(&scaling.scaling_type.as_str()) {
            return Err(model_error(format!(
                "rope_scaling.type is {:?}, which boostr does not support. Supported \
                 values are: {}.",
                scaling.scaling_type,
                SUPPORTED_ROPE_SCALING_TYPES.join(", ")
            )));
        }
    }

    if cfg.sliding_window == Some(0) {
        return Err(model_error(
            "sliding_window is set to 0: boostr treats 0 as the sentinel for \
             \"disabled\", so this reads as a window but silently means no window at \
             all. Remove sliding_window instead of setting it to 0.",
        ));
    }

    Ok(())
}

fn to_attention(cfg: &OxidizrModelConfig, shape: &LayerShape) -> Option<AttentionConfig> {
    if matches!(shape, LayerShape::SsmOnly) {
        return None;
    }
    Some(AttentionConfig {
        rope_sections: None,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.kv_heads,
        head_dim: cfg.head_dim,
        rope_theta: cfg.rope_theta,
        rope_scaling: cfg.rope_scaling.as_ref().map(to_rope_scaling),
        kv_latent_dim: cfg.kv_latent_dim,
        q_latent_dim: cfg.q_latent_dim,
        d_rope: cfg.d_rope,
        sliding_window: cfg.sliding_window,
        // oxidizr's own attention block (src/model.rs) has no ALiBi path, and
        // boostr exposes no autograd/`var_*` ALiBi-biased attention primitive
        // for it to call — so this is always false, never a config knob.
        use_alibi: false,
    })
}

/// Required `SsmConfig` fields with no `Option` fallback in boostr. Missing
/// any of these when `mamba_layers` is non-empty is a hard error rather than
/// a silent default, since a wrong SSM shape corrupts training silently.
fn required_ssm_dims(cfg: &OxidizrModelConfig) -> Result<(usize, usize, usize, usize)> {
    let num_heads = cfg
        .mamba2_num_heads
        .ok_or_else(|| model_error("mamba_layers set but mamba2_num_heads is missing"))?;
    let head_dim = cfg
        .mamba2_head_dim
        .ok_or_else(|| model_error("mamba_layers set but mamba2_head_dim is missing"))?;
    let state_size = cfg
        .mamba2_state_size
        .ok_or_else(|| model_error("mamba_layers set but mamba2_state_size is missing"))?;
    let chunk_size = cfg
        .mamba2_chunk_size
        .ok_or_else(|| model_error("mamba_layers set but mamba2_chunk_size is missing"))?;
    Ok((num_heads, head_dim, state_size, chunk_size))
}

/// Mamba1 has no head decomposition — it is a single SISO channel of width
/// `d_inner`. boostr's `SsmConfig` requires `num_heads`/`head_dim` regardless of
/// variant, and validates `hidden_size * expand == num_heads * head_dim`, so the
/// faithful encoding is one head that spans the whole inner width. The classic
/// Mamba1 constants (state 16, conv kernel 4, expand 2, chunk 64) match
/// `boostr::model::Mamba1Config::new`, which is what actually gets built.
fn to_mamba1_ssm(cfg: &OxidizrModelConfig) -> SsmConfig {
    let expand = cfg.mamba2_expand.unwrap_or(2);
    SsmConfig {
        variant: "mamba1".to_string(),
        num_heads: 1,
        head_dim: cfg.hidden_size * expand,
        state_size: cfg.mamba2_state_size.unwrap_or(16),
        chunk_size: cfg.mamba2_chunk_size.unwrap_or(64),
        n_groups: cfg.mamba2_n_groups.unwrap_or_else(default_n_groups),
        conv_kernel: cfg.mamba2_conv_kernel.unwrap_or(4),
        expand,
        complex_rope: None,
        mimo_rank: None,
        use_conv: None,
    }
}

fn to_ssm(cfg: &OxidizrModelConfig, has_mamba: bool) -> Result<Option<SsmConfig>> {
    if !has_mamba {
        return Ok(None);
    }
    // No `mamba2_num_heads` means bare Mamba1, which predates the head-based
    // Mamba2 shape and cannot supply those dims. Encode it as such rather than
    // rejecting the config for a field Mamba1 never had.
    if cfg.mamba2_num_heads.is_none() && !cfg.mamba3_enabled.unwrap_or(false) {
        return Ok(Some(to_mamba1_ssm(cfg)));
    }
    let (num_heads, head_dim, state_size, chunk_size) = required_ssm_dims(cfg)?;
    let mamba3 = cfg.mamba3_enabled.unwrap_or(false);
    Ok(Some(SsmConfig {
        variant: if mamba3 { "mamba3" } else { "mamba2" }.to_string(),
        num_heads,
        head_dim,
        state_size,
        chunk_size,
        n_groups: cfg.mamba2_n_groups.unwrap_or_else(default_n_groups),
        conv_kernel: cfg.mamba2_conv_kernel.unwrap_or_else(default_conv_kernel),
        expand: cfg.mamba2_expand.unwrap_or_else(default_expand),
        complex_rope: cfg.mamba3_complex_rope,
        mimo_rank: cfg.mamba3_mimo_rank,
        use_conv: cfg.mamba3_use_conv,
    }))
}

fn to_moe(cfg: &OxidizrModelConfig) -> Result<Option<MoeConfig>> {
    let Some(num_experts) = cfg.num_experts else {
        return Ok(None);
    };
    let experts_per_tok = cfg
        .experts_per_tok
        .ok_or_else(|| model_error("num_experts set but experts_per_tok is missing"))?;
    Ok(Some(MoeConfig {
        num_experts,
        experts_per_tok,
        // Always explicit: boostr reads an absent flag as `false`, while
        // oxidizr builds a shared expert unless the config says `false`.
        shared_expert: Some(cfg.shared_expert_enabled.unwrap_or(true)),
        intermediate_size: cfg.intermediate_size,
        // Deliberately boostr's own defaults, NOT read from oxidizr: the real
        // load-balance/z-loss coefficients live on `TrainerConfig` and drive
        // the actual training loss there. Duplicating them onto the
        // architecture config would create a second source of truth that
        // silently drifts from what training actually uses. Called rather than
        // copied as literals so they cannot drift from boostr either.
        load_balance_alpha: default_load_balance_alpha(),
        z_loss_alpha: default_z_loss_alpha(),
        norm_topk_prob: None,
    }))
}

fn to_hybrid_layers(
    shape: &LayerShape,
    ssm_layers: &[usize],
    num_layers: usize,
) -> Option<HybridConfig> {
    if !matches!(shape, LayerShape::Hybrid) {
        return None;
    }
    let attention_layers: Vec<usize> = (0..num_layers)
        .filter(|layer| !ssm_layers.contains(layer))
        .collect();
    Some(HybridConfig {
        ssm_layers: ssm_layers.to_vec(),
        attention_layers,
    })
}

impl OxidizrModelConfig {
    /// Convert this training-facing config into boostr's canonical
    /// [`ModelConfig`], failing loudly instead of substituting a default when
    /// a required boostr field has no oxidizr source.
    pub fn to_boostr(&self) -> Result<ModelConfig> {
        let ssm_layers = checked_mamba_layers(self)?;
        let gdn_layers = gdn::checked_gdn_layers(self, &ssm_layers)?;
        let shape = layer_shape(&ssm_layers, self.num_layers);
        let has_mamba = !ssm_layers.is_empty();
        let mamba3 = self.mamba3_enabled.unwrap_or(false);
        validate_attention_extras(self, &shape)?;
        validate_speech_layout(self)?;
        validate_lora(self, &shape)?;
        gdn::validate_gdn_roles(self, &ssm_layers, &gdn_layers)?;

        let moe = to_moe(self)?;
        let intermediate_size = if moe.is_some() {
            None
        } else {
            self.intermediate_size
        };

        let config = ModelConfig {
            model_type: model_type(&shape, mamba3).to_string(),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_layers: self.num_layers,
            max_seq_len: self.max_seq_len,
            intermediate_size,
            // oxidizr has no source field for this; take boostr's own default
            // rather than a copied literal so the two cannot drift.
            rms_norm_eps: default_rms_norm_eps(),
            attention: to_attention(self, &shape),
            ssm: to_ssm(self, has_mamba)?,
            moe,
            hybrid_layers: to_hybrid_layers(&shape, &ssm_layers, self.num_layers),
            tie_word_embeddings: self.tie_word_embeddings,
            grow_vocab: self.grow_vocab,
            // Not mapped: oxidizr-only fields (`name`, `tokenizer_vocab`, `dtype`)
            // have no boostr equivalent.
            vision: None,
            audio: None,
            // GDN layers stay out of boostr's config: `hybrid_layers` names
            // one SSM kind per model. See the `gdn` module.
            gdn: None,
            qwen35_attention: None,
            hadamard: None,
            block: Default::default(),
            quant_formats: Vec::new(),
        };

        config.validate().map_err(|e| model_error(e.to_string()))?;
        Ok(config)
    }
}

#[cfg(test)]
#[path = "config_convert_tests.rs"]
mod tests;
