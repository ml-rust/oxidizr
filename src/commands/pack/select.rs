//! Finding the weights files under a directory and picking the one to pack.

use anyhow::{bail, Context, Result};
use dialoguer::{theme::ColorfulTheme, Select};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::checkpoint_set::CheckpointLabel;

/// One weights file the trainer wrote.
#[derive(Debug, Clone)]
pub struct CheckpointInfo {
    pub path: PathBuf,
    /// Directory that holds the file, its `config.json` and its meta.
    pub dir: PathBuf,
    /// File name without the label, such as `nano_512_117m_f32`.
    pub prefix: String,
    pub label: CheckpointLabel,
    size_mb: f64,
}

impl CheckpointInfo {
    fn from_path(path: PathBuf, size_bytes: u64) -> Option<Self> {
        let file_name = path.file_name()?.to_str()?;
        let label = CheckpointLabel::of_weights_file(file_name)?;
        let prefix = file_name
            .strip_suffix(&label.weights_file_name(""))?
            .to_string();
        let dir = path.parent()?.to_path_buf();
        Some(Self {
            dir,
            prefix,
            label,
            size_mb: size_bytes as f64 / (1024.0 * 1024.0),
            path,
        })
    }

    pub fn display_name(&self) -> String {
        format!("{} - {:.1} MB", self.path.display(), self.size_mb)
    }

    /// Final first, then the best, then the steps from the newest.
    fn rank(&self) -> (u8, std::cmp::Reverse<usize>) {
        match self.label {
            CheckpointLabel::Final => (0, std::cmp::Reverse(0)),
            CheckpointLabel::Best => (1, std::cmp::Reverse(0)),
            CheckpointLabel::Step(step) => (2, std::cmp::Reverse(step)),
        }
    }
}

/// Every weights file under `checkpoint_dir`, one model after the other.
pub fn scan_checkpoints(checkpoint_dir: &Path) -> Result<Vec<CheckpointInfo>> {
    if !checkpoint_dir.exists() {
        bail!(
            "Checkpoint directory does not exist: {}",
            checkpoint_dir.display()
        );
    }
    let mut checkpoints = Vec::new();
    scan_into(checkpoint_dir, &mut checkpoints)?;
    checkpoints.sort_by(|a, b| (&a.dir, &a.prefix, a.rank()).cmp(&(&b.dir, &b.prefix, b.rank())));
    Ok(checkpoints)
}

fn scan_into(dir: &Path, checkpoints: &mut Vec<CheckpointInfo>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            scan_into(&path, checkpoints)?;
        } else {
            let size = entry.metadata()?.len();
            checkpoints.extend(CheckpointInfo::from_path(path, size));
        }
    }
    Ok(())
}

/// Picks a checkpoint by `selection`, or asks when it is `None`.
///
/// `latest` is the highest step, or the final checkpoint of a run that kept no
/// step. A selection that fits checkpoints of several models is an error.
pub fn select_checkpoint<'a>(
    checkpoints: &'a [CheckpointInfo],
    selection: Option<&str>,
) -> Result<&'a CheckpointInfo> {
    if checkpoints.is_empty() {
        bail!("No checkpoints found in directory");
    }
    let Some(selection) = selection else {
        return ask(checkpoints);
    };
    let labelled = |label| -> Vec<&CheckpointInfo> {
        checkpoints.iter().filter(|c| c.label == label).collect()
    };
    let found = match selection {
        "latest" => {
            let steps: Vec<_> = checkpoints
                .iter()
                .filter(|c| matches!(c.label, CheckpointLabel::Step(_)))
                .collect();
            if steps.is_empty() {
                labelled(CheckpointLabel::Final)
            } else {
                steps
            }
        }
        "final" => labelled(CheckpointLabel::Final),
        "best" => labelled(CheckpointLabel::Best),
        step => labelled(CheckpointLabel::Step(step.parse().context(
            "Invalid checkpoint selector. Use 'latest', 'final', 'best', or a step number",
        )?)),
    };

    let models: BTreeSet<_> = found.iter().map(|c| c.dir.join(&c.prefix)).collect();
    if models.len() > 1 {
        let models: Vec<_> = models.iter().map(|m| m.display().to_string()).collect();
        bail!(
            "Checkpoint '{selection}' exists for several models: {}. \
             Pass --checkpoint-dir with the directory of one model",
            models.join(", ")
        );
    }
    // One model's checkpoints are sorted, so the newest step comes first.
    found
        .first()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("Checkpoint '{selection}' not found"))
}

fn ask(checkpoints: &[CheckpointInfo]) -> Result<&CheckpointInfo> {
    let items: Vec<String> = checkpoints.iter().map(|c| c.display_name()).collect();
    let selection = Select::with_theme(&ColorfulTheme::default())
        .with_prompt("Select a checkpoint to pack")
        .items(&items)
        .default(0)
        .interact()
        .context("Failed to get user selection")?;
    Ok(&checkpoints[selection])
}

#[cfg(test)]
mod tests {
    use super::super::scratch::Scratch;
    use super::*;

    fn found(names: &[&str]) -> Vec<CheckpointInfo> {
        let dir = Scratch::new();
        for name in names {
            let path = dir.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        }
        scan_checkpoints(dir.path()).unwrap()
    }

    fn picked(checkpoints: &[CheckpointInfo], selection: &str) -> String {
        let info = select_checkpoint(checkpoints, Some(selection)).unwrap();
        info.path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    }

    const RUN: [&str; 6] = [
        "a/m_step_900.safetensors",
        "a/m_step_1000.safetensors",
        "a/m_step_1000.optimizer.safetensors",
        "a/m_best.safetensors",
        "a/m_final.safetensors",
        "a/m_final.optimizer.safetensors",
    ];

    #[test]
    fn each_selector_finds_its_checkpoint() {
        let all = found(&RUN);
        assert_eq!(all.len(), 4, "optimizer files are not checkpoints");
        assert!(all.iter().all(|c| c.prefix == "m"));
        assert_eq!(picked(&all, "latest"), "m_step_1000.safetensors");
        assert_eq!(picked(&all, "900"), "m_step_900.safetensors");
        assert_eq!(picked(&all, "final"), "m_final.safetensors");
        assert_eq!(picked(&all, "best"), "m_best.safetensors");
        assert!(select_checkpoint(&all, Some("7")).is_err());
        assert!(select_checkpoint(&all, Some("newest")).is_err());
    }

    #[test]
    fn latest_is_the_final_checkpoint_when_no_step_was_kept() {
        let all = found(&["a/m_final.safetensors", "a/m_best.safetensors"]);
        assert_eq!(picked(&all, "latest"), "m_final.safetensors");
    }

    #[test]
    fn a_selection_that_fits_two_models_is_an_error() {
        let all = found(&[
            "a/m_final.safetensors",
            "b/n_final.safetensors",
            "b/n_step_5.safetensors",
        ]);
        let err = select_checkpoint(&all, Some("final")).unwrap_err();
        assert!(err.to_string().contains("several models"), "{err}");
        assert_eq!(picked(&all, "5"), "n_step_5.safetensors");
    }
}
