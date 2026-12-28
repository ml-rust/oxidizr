# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-28

### Breaking

- Training and speech corpus preparation now require boostr 0.17 and voxr 0.16.
- Building now requires Rust 1.95 or newer.

### Changed

- Updated direct dependencies to newer compatible releases.

## [0.2.0] - 2026-12-27

### Changed

- Training now requires boostr 0.16.1, splintr 0.22.3, and voxr 0.15.0.
- Interactive packing lists every weights file, accepts best as a checkpoint name, and stops with an error when a name matches more than one model.

### Fixed

- Checkpoint packing finds step checkpoints instead of only final ones, so selecting latest packs the right file.
- Model cards read training figures from the run that saved the checkpoint instead of the newest run of any model. Pass the run directory flag for checkpoints saved by earlier releases.
- Model cards report the exact parameter count and precision of the weights.
- Checkpoint packing copies configured sidecar files such as a custom vocabulary. Copy those files by hand for checkpoints saved by earlier releases.

## [0.1.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.
