# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `boostr` 0.16 is required.
- `oxidizr pack` lists every weights file in interactive mode, takes `best` as a checkpoint name, and returns an error when a name fits several models.

### Fixed

- `oxidizr pack --checkpoint` finds step checkpoints, where it saw only final ones and `latest` packed the wrong file.
- Model cards take their training figures from the run that saved the checkpoint, where they used the newest run of any model. Pass `--run-dir` for runs of earlier releases.
- Model cards state the exact parameter count and precision of the weights.
- `oxidizr pack` includes the files of `trainer.checkpoint_sidecars`, such as a custom vocabulary. Checkpoints of earlier releases need these copied by hand.

## [0.1.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.
