<div align="center">

# oxidizr

<h3>LLM training framework in Rust. Train models from a YAML config with no Python.</h3>

<p>
Trains GPT-style language models from a YAML config and a tokenized dataset.
Supports dense GQA transformers, Mamba1, Mamba2, Mamba3, MLA, and MoE layers
on CPU or CUDA, built on <a href="https://github.com/ml-rust/boostr">boostr</a>.
</p>

<p>
  <a href="https://docs.rs/oxidizr"><strong>Docs</strong></a>
  ·
  <a href="https://crates.io/crates/oxidizr"><strong>Crate</strong></a>
  ·
  <a href="#bring-your-own-config-and-data"><strong>Config</strong></a>
  ·
  <a href="#cli-reference"><strong>CLI</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
  ·
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://crates.io/crates/oxidizr">
    <img src="https://img.shields.io/crates/v/oxidizr" alt="crates.io">
  </a>
  <a href="https://docs.rs/oxidizr">
    <img src="https://img.shields.io/docsrs/oxidizr" alt="docs.rs">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/crates/l/oxidizr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/oxidizr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/oxidizr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

## What is oxidizr

oxidizr trains a language model from two inputs:

1. **A YAML config** that defines the architecture, optimizer, and training schedule.
2. **A tokenized dataset** stored as a binary file of `u32` tokens.

oxidizr runs the training loop, optimizer, checkpointing, and metrics. It writes
checkpoints as `.safetensors` files and packages them for distribution.

- Language: training runs in Rust on [boostr](https://github.com/ml-rust/boostr) and [numr](https://github.com/ml-rust/numr). Training needs no Python. Only the optional `push` command uses Python tools, through the `hf` CLI.
- Hardware: CPU, and NVIDIA GPUs through the `cuda` feature. Multi-GPU on one machine needs `cuda,nccl`.
- Serve a trained model with [blazr](https://github.com/ml-rust/blazr).
- Not supported yet: FSDP, ZeRO sharding, tensor parallelism, pipeline parallelism, and training across machines. blazr cannot serve Gated DeltaNet layers yet.

| Layer | Config keys | Notes |
|-------|-------------|-------|
| Dense GQA transformer | `kv_heads`, with `kv_latent_dim` unset | Grouped-query attention with RoPE and RMSNorm |
| MLA (Multi-Head Latent Attention) | `kv_latent_dim`, `q_latent_dim`, `d_rope` | Compressed KV cache |
| Mamba1 | `mamba_layers`, with `mamba2_num_heads` unset | Selective state-space layers |
| Mamba2 | `mamba_layers`, `mamba2_*` | State Space Duality (SSD) |
| Mamba3 | `mamba3_enabled: true`, `mamba2_*` | Trapezoidal discretization. Optional `mamba3_complex_rope`, `mamba3_mimo_rank` |
| MoE (Mixture of Experts) | `num_experts`, `experts_per_tok`, `shared_expert_enabled` | Top-k routing with a load-balance loss |
| Gated DeltaNet | `gdn_layers`, `gdn` | Qwen3.5 / Qwen3-Next linear attention. Mixes with Mamba and attention layers. blazr cannot serve it yet. Tested on CPU only |

Layers mix within one model. `mamba_layers` lists the SSM layer indices, and every other layer uses attention.

Mamba2 and Mamba3 require `hidden_size * mamba2_expand == mamba2_num_heads * mamba2_head_dim`. For example, `384 * 2 == 48 * 16`.

## Installation

oxidizr needs a Rust toolchain. It fetches `boostr` from crates.io. Clone and build:

```bash
git clone https://github.com/ml-rust/oxidizr
cd oxidizr
cargo build --release
```

Add `--features cuda` to the build for GPU support. The CUDA build uses the toolkit installed on the system.

## Quick Start

Build the project, download the educational dataset, and start training:

```bash
git clone https://github.com/ml-rust/oxidizr
cd oxidizr
cargo build --release

pip install huggingface_hub   # only to download this dataset
hf download fs90/nano-start-data-bin --local-dir data/nano-start/tokenized --repo-type dataset

cargo run --release -- train -f models/nano-start/nano-start.yaml -d data/nano-start/tokenized/combined.bin
```

The default build trains on CPU. Checkpoints for this config go to `./checkpoints/nano-start`.

To train on a GPU, build and run with `--features cuda`:

```bash
cargo run --release --features cuda -- train -f models/nano-start/nano-start.yaml -d data/nano-start/tokenized/combined.bin
```

After training, package the model. See [Model Distribution](#model-distribution).

## Bring Your Own Config and Data

### Write a Config

A config has two top-level keys: `model` and `trainer`. This dense GQA example is a complete starting point:

```yaml
# my-model.yaml
model:
  name: my-model
  hidden_size: 512
  num_layers: 8
  num_heads: 8
  kv_heads: 4              # Fewer KV heads than query heads (GQA)
  intermediate_size: 2048
  vocab_size: 100315
  tokenizer_vocab: cl100k_base   # Must match the tokenizer that produced the data
  max_seq_len: 512
  rope_theta: 10000.0

trainer:
  target_device: gpu
  learning_rate: 0.0003
  batch_size: 2
  gradient_accumulation: 1
  max_steps: 5000
  num_epochs: 2
  checkpoint_dir: "./checkpoints/my-model"
  log_interval: 10
  save_interval: 500
  max_checkpoints: 3
  load_balance_alpha: 0.0  # MoE auxiliary loss weight. Required. 0.0 disables it.
```

Run it:

```bash
cargo run --release -- train -f my-model.yaml -d data/my-dataset.bin
```

`tokenizer_vocab` is required. Set it to `cl100k_base`, `o200k_base`, `llama3`, `deepseek_v3`, or `custom`.

Key `trainer` fields:

| Field | Purpose |
|-------|---------|
| `learning_rate`, `batch_size`, `gradient_accumulation` | Optimizer step size and batch shape |
| `max_steps`, `num_epochs` | Training length |
| `warmup_steps`, `lr_schedule`, `min_lr_ratio` | Warmup, then `constant`, `cosine`, `linear` or `wsd` decay. Logged rates are the rates each step applied |
| `weight_decay`, `weight_decay_rule`, `no_decay_patterns` | AdamW decay coefficient, and the parameters it applies to. `skip_1d` (fresh-run default) skips norms, biases and SSM `a_log`/`D`. `decay_all` decays everything. `skip_all` decays nothing. A resume keeps the checkpoint's rule |
| `checkpoint_dir`, `save_interval`, `max_checkpoints` | Checkpoint location, frequency, and retention (`0` keeps all) |
| `log_interval` | Steps between metric updates. Each update reports tokens and tokens per second over every rank |
| `metrics.peak_tflops` | One device's peak TFLOP/s. Set, the logs report MFU. Absent, no MFU |
| `spike_guard` | Loss-spike guard: an EMA of the step loss over `window` steps. A loss `z_threshold` std above it after `min_steps` losses is a spike. `action: skip` skips its optimizer step, `warn` reports it. Absent, nothing changes |
| `eval` | Validation on `holdout_rows`, `holdout_fraction` or a `data_file`, every `interval` steps over `batches` batches. `early_stopping` (`patience`, `min_delta`) stops the run cleanly. A new best writes the `best` checkpoint. Absent, nothing changes |
| `target_device` | `gpu` or `cpu`. The CLI `--target-device` overrides it |
| `load_balance_alpha` | MoE load-balance loss weight |

The full key reference is in [docs/configuration.md](docs/configuration.md).

Behavior changes that alter what an existing config trains:

- MLA (`kv_latent_dim`) applies `rope_scaling`. It used to ignore it. A checkpoint trained before this change with `kv_latent_dim` and `rope_scaling` resumes with different rotary frequencies.
- MLA refuses an explicit `head_dim` other than `hidden_size / num_heads`.
- A fresh run with no `weight_decay_rule` uses `skip_1d`. A resume keeps the checkpoint's rule.

See [Behavior Changes](docs/configuration.md#behavior-changes).

### Sample Configs

Start from a file in `models/`. [models/README.md](models/README.md) describes each one. `models/nano-start/nano-start.yaml` is the educational hybrid model (Mamba2 + MLA + MoE).

### Prepare the Data

oxidizr memory-maps a binary file of little-endian `u32` tokens. The tokenizer must match `model.tokenizer_vocab`.

`oxidizr tokenize` writes that file from `.txt` and `.jsonl` inputs:

```bash
cargo run --release --features vocab-llama3 -- tokenize \
  -i data/raw -o data/my-dataset.bin --tokenizer llama3
```

A vocabulary name needs its `vocab-*` feature. A `tokenizer.json` path needs none.
See [Tokenization](docs/data/tokenization.md).

Pass the file with `-d`. Without `-d`, `train` generates 1,000,000 random tokens for a smoke test.

The `oxidizr::data::create_dummy_data(vocab_size, total_tokens)` function returns the same random tokens as a `Vec<u32>`.

## CLI Reference

```bash
oxidizr <SUBCOMMAND> [OPTIONS]
```

| Subcommand | Purpose | Feature |
|------------|---------|---------|
| `train` | Train a model. `oxidizr -f <config>` runs `train` without the subcommand | none |
| `import` | Convert a HuggingFace checkpoint to an oxidizr checkpoint (`-f`, `-m`, `-d`, `-o`) | none |
| `merge` | Fold LoRA adapters into base weights (`-f`, `-c`, `-o`) | none |
| `pack` | Package a checkpoint for distribution | none |
| `push` | Upload a packaged model to the HuggingFace Hub | `huggingface` |
| `prep-corpus` | Build a packed speech-LM corpus from audio recordings | `audio` |

Common `train` flags:

| Flag | Default | Purpose |
|------|---------|---------|
| `-f, --config <FILE>` | `models/nano.yaml` | YAML config |
| `-d, --data <FILE>` | 1,000,000 random tokens | Memory-mapped `u32` token file |
| `--target-device <gpu\|cpu>` | Config `trainer.target_device` | Device. A build without `cuda` runs on CPU |
| `--batch-size`, `--seq-len`, `--grad-accum`, `--max-steps` | Config | Override the config value. `--batch-size` is the batch of one GPU |
| `--resume <PATH\|auto>` | None | Resume from a `.safetensors` checkpoint, or the latest one. Restores weights, optimizer state and data position |
| `--gpus <IDS>` | Config `trainer.distributed.gpu_ids`, else the default GPU | GPU ids, one data-parallel rank per id, for example `0,1`. More than one id needs `--features cuda,nccl` |
| `--sync-backend <single\|cpu\|nccl>` | Config `trainer.distributed.backend` | Gradient sync. NCCL is the only multi-GPU backend. `cpu` and an explicit `single` refuse more than one GPU |
| `--prefetch <N>` | `0` | Batches to prefetch on a background thread |
| `--max-checkpoints <N>` | `10` | Checkpoints to keep. `0` keeps all |
| `--dtype <f32\|f16\|bf16>` | Config `model.dtype` (`f32`) | Model precision |
| `--checkpoint-dir <DIR>` | Config `trainer.checkpoint_dir` | Checkpoint directory |
| `--headless` | Off | Print JSON metrics only. Use in CI, pipes, and non-interactive shells |
| `--run-dir <DIR>` | `$OXIDIZED_RUN_DIR`, else `./runs/<timestamp>` | Directory for `run.json`, `steps.json` and `evals.json` |

Every run writes `run.json` to its run directory when it ends, in both output modes. It records `status` (`completed` or `failed`), the error text of a failed run, the final step, the last loss, and start and end times. `train` exits with code 1 when the run failed. `steps.json` holds one JSON line per log interval and one for the first step of each session.

Without `--headless`, `train` shows a progress bar. Run `oxidizr <SUBCOMMAND> --help` for every flag. [docs/cli.md](docs/cli.md) documents each subcommand.

## Model Distribution

Package a checkpoint, then upload it:

```bash
oxidizr pack --checkpoint latest      # Or: final, best, or a step number. Omit to pick interactively
cargo build --release --features huggingface
pip install huggingface_hub
oxidizr push --model hf/<username>/<model-name>
```

`pack` writes `model.safetensors`, `config.json`, and a generated `README.md` to `hf/<username>/<model>/`. It also copies the checkpoint's sidecar files, and the `run.json` of the run that saved it as `training_config.json`.

`push` runs the `hf` CLI, so `hf` must be on `PATH`. It accepts `--private`, `-t, --token`, and `-y, --yes`.

Put these values in a `.env` file, copied from `.env.example`:

```env
HF_USERNAME=your-username
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Get a token from the [HuggingFace token page](https://huggingface.co/settings/tokens). See [hf/README.md](hf/README.md) and [docs/cli.md](docs/cli.md) for the full flag list.

## Multi-GPU Training

A build with `--features cuda,nccl` trains one model on several GPUs of one machine. This is data parallelism: every GPU holds a full replica.

```bash
cargo build --release --features cuda,nccl
./target/release/oxidizr train -f models/nano.yaml --gpus 0,1
```

- `--gpus 0,1` starts one rank per GPU, in one process. Rank `i` uses the i-th id. An id named twice is an error.
- `batch_size` is the batch of one GPU. One optimizer step reads `batch_size x GPUs x gradient_accumulation` rows. Two GPUs at `batch_size: 4` match one GPU at `batch_size: 8` up to float rounding.
- Each step sums the gradients of every GPU with one NCCL all-reduce. Every replica stays bit-equal.
- Rank 0 alone prints, evaluates, and writes `run.json`, `steps.json`, `evals.json` and the checkpoints. Its early-stop decision reaches every rank.
- A failure or panic on one GPU aborts the others. The run fails with the error of the rank that failed first.
- The checkpoint meta records `world_size`. A resume needs the same GPU count. A checkpoint of another count is an error that names both counts.
- `--target-device cpu` with more than one id is an error. A build without `nccl` refuses more than one id with the feature to add.

Not supported: FSDP, ZeRO sharding, tensor parallelism, pipeline parallelism, and more than one machine.

The CPU test suite runs every data-parallel path on in-process CPU ranks. The NCCL communicator, the NCCL abort, and the multi-GPU device setup are untested on real GPUs.

## Tracking a Run

Each run keeps its own history in its run directory:

| File | Holds |
|------|-------|
| `run.json` | One record of the finished run |
| `steps.json` | One JSON object per log interval |
| `evals.json` | One JSON object per eval. Absent for a run without `trainer.eval` |

A build with `--features tensorboard` also writes TensorBoard event files of the training and eval scalars. `--headless` prints JSON metrics to stdout. `--resume` continues a run from its weights, optimizer state and data position.

## Features

| Feature | Default | Enables |
|---------|---------|---------|
| `f16` | On | F16 and BF16 dtypes |
| `cuda` | Off | CUDA backend (boostr CubeCL), and GPU memory per process from NVML, loaded at run time |
| `tensorboard` | Off | TensorBoard event files of the training and eval scalars in the run directory |
| `nccl` | Off | Multi-GPU data parallelism over NCCL. Implies `cuda` |
| `huggingface` | Off | `push` command |
| `audio` | Off | `prep-corpus` command, with the voxr corpus pipeline and the Whisper, NeuCodec, and Silero VAD models |
| `vocab-<name>` | Off | Bundled tokenizer vocabulary for `tokenize --tokenizer <name>` and `prep-corpus --tokenizer <name>` |
| `vocabs` | Off | Every bundled vocabulary |

Bundled vocabulary names: `cl100k`, `o200k`, `gpt-oss`, `phi4`, `olmo2`, `llama3`, `llama2`, `deepseek`, `qwen`, `glm`, `gemma2`, `gemma3`, `gemma4`, `kimi`, `mistral`, `modernbert`.

Example: `cargo build --release --features cuda,huggingface`.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for build, test, and lint commands, and the project layout.

Documentation: [docs/README.md](docs/README.md) indexes the guides. [docs/configuration.md](docs/configuration.md) is the config reference. [docs/cli.md](docs/cli.md) is the CLI reference. [docs/architecture/overview.md](docs/architecture/overview.md) describes the design.

## Citation

```bibtex
@software{oxidizr,
  author = {Farhan Syah},
  title = {oxidizr: A Rust-based LLM training framework},
  year = {2025},
  url = {https://github.com/ml-rust/oxidizr}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and checks.

Questions and design discussion happen on [Discord](https://discord.gg/jBhFk9kHPg).

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE).
