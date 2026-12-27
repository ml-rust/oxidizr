//! Pack command implementation
//!
//! Packages a trained model for distribution to HuggingFace Hub.

use anyhow::{Context, Result};
use clap::Args;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use boostr::format::SafeTensors;
use boostr::model::UniversalConfig;

use crate::checkpoint_sidecars::packed_sidecars;
use crate::run_record::RunRecord;

mod run_stats;
mod select;

use run_stats::{training_of, TrainingStats};
use select::{scan_checkpoints, select_checkpoint};

/// Pack command arguments
#[derive(Args, Debug)]
pub struct PackArgs {
    /// Checkpoint directory to scan
    #[arg(long, default_value = "./checkpoints")]
    pub checkpoint_dir: String,

    /// Specific checkpoint to pack ("latest", "final", "best", or step number)
    #[arg(short = 'c', long)]
    pub checkpoint: Option<String>,

    /// Model name for the package (default: derived from checkpoint)
    #[arg(short = 'n', long)]
    pub name: Option<String>,

    /// Output directory (default: hf/{username}/{model})
    #[arg(short = 'o', long)]
    pub output: Option<String>,

    /// HuggingFace username (overrides .env HF_USERNAME)
    #[arg(short = 'u', long)]
    pub username: Option<String>,

    /// Run directory of the checkpoint (default: the run in ./runs that saved it)
    #[arg(long)]
    pub run_dir: Option<String>,
}

/// Mamba (SSM) layer count: every layer under a pure-SSM config, the
/// `hybrid_layers.ssm_layers` count under a hybrid one, 0 for dense attention.
fn mamba_layer_count(config: &UniversalConfig) -> usize {
    if let Some(hybrid) = &config.hybrid_layers {
        hybrid.ssm_layers.len()
    } else if config.ssm.is_some() {
        config.num_layers
    } else {
        0
    }
}

/// True when the SSM config's variant is Mamba3, not Mamba2/Mamba1.
fn is_mamba3(config: &UniversalConfig) -> bool {
    config.ssm.as_ref().is_some_and(|s| s.variant == "mamba3")
}

/// True for MLA (Multi-Head Latent Attention): the attention block compresses
/// its KV cache into `kv_latent_dim`.
fn is_mla(config: &UniversalConfig) -> bool {
    config
        .attention
        .as_ref()
        .is_some_and(|a| a.kv_latent_dim.is_some())
}

/// Parameter count and precision, read from the header of a weights file.
struct WeightsSummary {
    params: usize,
    /// Data types of the tensors, such as `F32`.
    precision: String,
}

impl WeightsSummary {
    fn read(path: &Path) -> Result<Self> {
        let weights = SafeTensors::open(path)
            .with_context(|| format!("Failed to read weights '{}'", path.display()))?;
        let names: Vec<String> = weights.tensor_names().map(str::to_string).collect();
        let mut params = 0;
        let mut dtypes = BTreeSet::new();
        for name in &names {
            let info = weights.tensor_info(name)?;
            params += info.numel();
            dtypes.insert(format!("{:?}", info.dtype));
        }
        Ok(Self {
            params,
            precision: dtypes.into_iter().collect::<Vec<_>>().join(", "),
        })
    }
}

/// Generate model card README.md
fn generate_model_card(
    model_name: &str,
    username: &str,
    config: &UniversalConfig,
    weights: &WeightsSummary,
    stats: &TrainingStats,
) -> String {
    let arch_desc = describe_architecture(config);
    let param_count = format_param_count(weights.params);
    let repo_id = format!("{}/{}", username, model_name);

    // Build tags
    let mut tags = vec!["oxidizr", "llm"];
    if config.ssm.is_some() {
        tags.push("mamba");
    }
    if is_mla(config) {
        tags.push("mla");
    }
    if config.moe.is_some() {
        tags.push("moe");
    }
    let tags_str = tags
        .iter()
        .map(|t| format!("- {}", t))
        .collect::<Vec<_>>()
        .join("\n");

    // Training stats
    let mut training_info = String::new();
    if let Some(loss) = stats.loss {
        training_info.push_str(&format!("- **Training Loss:** {:.4}\n", loss));
    }
    if let Some(step) = stats.step {
        training_info.push_str(&format!("- **Training Steps:** {}\n", step));
    }
    if let Some(lr) = stats.learning_rate {
        training_info.push_str(&format!("- **Learning Rate:** {:.2e}\n", lr));
    }

    format!(
        r#"---
license: apache-2.0
library_name: oxidizr
tags:
{tags}
pipeline_tag: text-generation
---

# {model_name}

> {arch_desc} model with {params} parameters

Trained with [oxidizr](https://github.com/ml-rust/oxidizr), a Rust-based LLM training framework.

## Overview

{arch_details}

**Key Specifications:**
- **Parameters:** {params}
- **Context Length:** {max_seq} tokens
- **Vocabulary:** {vocab_size} tokens ([splintr](https://github.com/ml-rust/splintr) tokenizer)
{training_info}
## Quick Start

```bash
# Install blazr (recommended inference server)
cargo install blazr

# Generate text
blazr generate --model {repo_id} --prompt "Hello, world!"

# Start API server
blazr serve --model {repo_id} --port 8080
```

## Usage

### Command Line

```bash
# Basic generation
blazr generate --model {repo_id} --prompt "Your prompt here" --max-tokens 100

# With sampling parameters
blazr generate --model {repo_id} \
  --prompt "Once upon a time" \
  --max-tokens 200 \
  --temperature 0.8 \
  --top-p 0.9
```

### API Server

```bash
# Start the server
blazr serve --model {repo_id} --port 8080

# The server provides OpenAI-compatible endpoints:
# - POST /v1/completions
# - POST /v1/chat/completions
# - GET  /v1/models
```

### Python Client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")

# Chat completion
response = client.chat.completions.create(
    model="{repo_id}",
    messages=[{{"role": "user", "content": "Hello!"}}],
    max_tokens=100
)
print(response.choices[0].message.content)
```

### Manual Download

```bash
# Using huggingface-cli
huggingface-cli download {repo_id} --local-dir ./model

# Then run locally
blazr generate --model ./model --prompt "Hello!"
```

## Important Notes

> **This model requires [blazr](https://github.com/ml-rust/blazr) for inference.**

Standard inference tools (llama.cpp, vLLM, Transformers, etc.) do not support this architecture. The model uses:

- **Custom architecture:** {arch_desc}, trained with [oxidizr](https://github.com/ml-rust/oxidizr)
- **Custom tokenizer:** [splintr](https://github.com/ml-rust/splintr) BPE tokenizer with specialized tokens

## Model Card

| Property | Value |
|----------|-------|
| Architecture | {arch_desc} |
| Parameters | {params} |
| Hidden Size | {hidden} |
| Layers | {layers} |
| Vocab Size | {vocab_size} |
| Max Sequence Length | {max_seq} |
| Precision | {precision} |
| License | Apache-2.0 |

## Links

- **Inference:** [blazr](https://github.com/ml-rust/blazr)
- **Training:** [oxidizr](https://github.com/ml-rust/oxidizr)
- **Tokenizer:** [splintr](https://github.com/ml-rust/splintr)
"#,
        tags = tags_str,
        model_name = model_name,
        arch_desc = arch_desc,
        params = param_count,
        precision = weights.precision,
        arch_details = describe_architecture_details(config),
        max_seq = config.max_seq_len,
        vocab_size = config.vocab_size,
        training_info = training_info,
        repo_id = repo_id,
        hidden = config.hidden_size,
        layers = config.num_layers,
    )
}

/// Generate detailed architecture description for README
fn describe_architecture_details(config: &UniversalConfig) -> String {
    let mut lines = Vec::new();

    let mamba_count = mamba_layer_count(config);
    let attn_count = config.num_layers.saturating_sub(mamba_count);

    // Determine if hybrid or pure architecture
    if mamba_count > 0 && attn_count > 0 {
        lines.push("This model uses a hybrid architecture with:".to_string());
    } else if mamba_count > 0 {
        lines.push("This model uses a pure Mamba architecture with:".to_string());
    } else {
        lines.push("This model architecture includes:".to_string());
    }

    // Mamba layers
    if mamba_count > 0 {
        let mamba_type = if is_mamba3(config) {
            "Mamba3"
        } else {
            "Mamba2"
        };
        lines.push(format!(
            "- **{} {} layers** - State Space Model (SSM) for efficient sequence modeling",
            mamba_count, mamba_type
        ));
    }

    // Attention layers
    if attn_count > 0 {
        if is_mla(config) {
            lines.push(format!(
                "- **{} MLA (Multi-Head Latent Attention) layers** - Compressed KV cache attention",
                attn_count
            ));
        } else {
            lines.push(format!(
                "- **{} Attention layers** - Standard multi-head attention",
                attn_count
            ));
        }
    }

    // MoE
    if let Some(moe) = &config.moe {
        let shared = if moe.has_shared_expert() {
            " + shared expert"
        } else {
            ""
        };
        lines.push(format!(
            "- **MoE (Mixture of Experts)** - {} experts{}, top-{} routing",
            moe.num_experts, shared, moe.experts_per_tok
        ));
    }

    lines.join("\n")
}

/// Describe the model architecture
fn describe_architecture(config: &UniversalConfig) -> String {
    let mut parts = Vec::new();

    // Mamba layers
    let mamba_count = mamba_layer_count(config);
    if mamba_count > 0 {
        if is_mamba3(config) {
            parts.push(format!("{} Mamba3", mamba_count));
        } else {
            parts.push(format!("{} Mamba2", mamba_count));
        }
    }

    // Attention layers (saturating_sub prevents underflow)
    let attn_count = config.num_layers.saturating_sub(mamba_count);
    if attn_count > 0 {
        if is_mla(config) {
            parts.push(format!("{} MLA", attn_count));
        } else {
            parts.push(format!("{} Attention", attn_count));
        }
    }

    // MoE
    if let Some(moe) = &config.moe {
        let num_experts = moe.num_experts;
        let experts_per_tok = moe.experts_per_tok;
        parts.push(format!(
            "MoE ({} experts, top-{})",
            num_experts, experts_per_tok
        ));
    }

    if parts.is_empty() {
        "Transformer".to_string()
    } else {
        parts.join(" + ")
    }
}

/// A parameter count in short form, such as `1.50B`, `117.00M` or `12K`.
fn format_param_count(total: usize) -> String {
    if total > 1_000_000_000 {
        format!("{:.2}B", total as f64 / 1_000_000_000.0)
    } else if total > 1_000_000 {
        format!("{:.2}M", total as f64 / 1_000_000.0)
    } else {
        format!("{}K", total / 1000)
    }
}

/// Run the pack command
pub fn run_pack(args: PackArgs) -> Result<()> {
    // Load .env file if it exists
    let _ = dotenvy::dotenv();

    // Get HuggingFace username
    let username = args
        .username
        .or_else(|| std::env::var("HF_USERNAME").ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "HuggingFace username not specified. Use --username or set HF_USERNAME in .env"
            )
        })?;

    println!("📦 Oxidizr Model Packer");
    println!("========================\n");

    // Scan checkpoints
    let checkpoint_dir = Path::new(&args.checkpoint_dir);
    println!("Scanning checkpoints in: {}", checkpoint_dir.display());

    let checkpoints = scan_checkpoints(checkpoint_dir)?;
    println!("Found {} checkpoint(s)\n", checkpoints.len());

    // Select checkpoint
    let checkpoint = select_checkpoint(&checkpoints, args.checkpoint.as_deref())?;
    println!("Selected: {}\n", checkpoint.display_name());

    // Load config.json from checkpoint's parent directory (e.g., ./checkpoints/nano-start/)
    let checkpoint_parent = &checkpoint.dir;
    let config_path = checkpoint_parent.join("config.json");
    if !config_path.exists() {
        return Err(anyhow::anyhow!(
            "config.json not found in {}. Was this model trained with oxidizr?",
            checkpoint_parent.display()
        ));
    }

    let config_content = fs::read_to_string(&config_path)?;
    let mut config: UniversalConfig =
        serde_json::from_str(&config_content).context("Failed to parse config.json")?;
    let repaired = crate::checkpoint_config::repair_legacy_shared_expert(&mut config);

    // Determine model name
    let model_name = args.name.unwrap_or_else(|| checkpoint.prefix.clone());

    // Determine output directory
    let output_dir = args
        .output
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("hf").join(&username).join(&model_name));

    println!("Packing model: {}", model_name);
    println!("Output directory: {}\n", output_dir.display());

    // Create output directory
    fs::create_dir_all(&output_dir)?;

    // Copy model weights
    let model_dest = output_dir.join("model.safetensors");
    println!("  Copying model weights...");
    fs::copy(&checkpoint.path, &model_dest)?;

    // Copy config.json
    let config_dest = output_dir.join("config.json");
    if repaired {
        println!("  Writing config.json with moe.shared_expert: true (older files hold null)...");
        let json =
            serde_json::to_string_pretty(&config).context("Failed to serialize config.json")?;
        fs::write(&config_dest, json)
            .with_context(|| format!("Failed to write {}", config_dest.display()))?;
    } else {
        println!("  Copying config.json...");
        fs::copy(&config_path, &config_dest)?;
    }

    // The files the weights cannot be read without, such as a custom vocab
    let sidecars = packed_sidecars(checkpoint_parent)?;
    for name in &sidecars {
        println!("  Copying {name}...");
        fs::copy(checkpoint_parent.join(name), output_dir.join(name))
            .with_context(|| format!("Failed to copy checkpoint sidecar '{name}'"))?;
    }

    // The run that trained this checkpoint
    let run_dir = args.run_dir.as_deref().map(Path::new);
    let (run_dir, stats) = training_of(checkpoint, run_dir, Path::new("./runs"));
    match &run_dir {
        Some(run_dir) => {
            let run_json = RunRecord::path_in(run_dir);
            println!("  Copying run.json as training_config.json...");
            fs::copy(&run_json, output_dir.join("training_config.json"))
                .with_context(|| format!("Failed to copy '{}'", run_json.display()))?;
        }
        None => println!("  No run found for this checkpoint. Name it with --run-dir"),
    }

    // Generate model card README.md
    println!("  Generating README.md (model card)...");
    let weights = WeightsSummary::read(&checkpoint.path)?;
    let model_card = generate_model_card(&model_name, &username, &config, &weights, &stats);
    fs::write(output_dir.join("README.md"), model_card)?;

    println!("\n✅ Model packed successfully!");
    println!("\nOutput files:");
    println!("  - {}/model.safetensors", output_dir.display());
    println!("  - {}/config.json", output_dir.display());
    for name in &sidecars {
        println!("  - {}/{name}", output_dir.display());
    }
    println!("  - {}/README.md", output_dir.display());

    println!("\nNext steps:");
    println!("  1. Review the generated README.md");
    println!(
        "  2. Push to HuggingFace: oxidizr push --model {}",
        output_dir.display()
    );
    println!("     (requires --features huggingface)");

    Ok(())
}

#[cfg(test)]
mod scratch {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An empty directory that goes away with the value.
    pub struct Scratch(PathBuf);

    impl Scratch {
        pub fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("oxidizr-pack-test-{}-{id}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }
}
