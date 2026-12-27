//! The training run behind a checkpoint, for the figures of the model card.

use std::path::{Path, PathBuf};

use super::select::CheckpointInfo;
use crate::config::CheckpointMeta;
use crate::run_record::{RunRecord, StepRecord, STEPS_FILE};

/// Training figures at the packed checkpoint.
#[derive(Debug, Default, PartialEq)]
pub struct TrainingStats {
    pub loss: Option<f64>,
    pub step: Option<usize>,
    pub learning_rate: Option<f64>,
}

/// Completed steps of `checkpoint`, from the meta beside it.
fn checkpoint_step(checkpoint: &CheckpointInfo) -> Option<usize> {
    let meta = checkpoint.dir.join(checkpoint.label.meta_file_name());
    let content = std::fs::read_to_string(meta).ok()?;
    let meta: CheckpointMeta = serde_json::from_str(&content).ok()?;
    Some(meta.step)
}

/// The run under `runs_dir` that wrote `checkpoint`: the last one to end that
/// saved to the checkpoint's directory and reached its step.
///
/// Runs of older releases did not record their checkpoint directory. They
/// never match, since their figures could belong to another model.
fn run_of(checkpoint: &CheckpointInfo, step: usize, runs_dir: &Path) -> Option<PathBuf> {
    let dir = checkpoint.dir.canonicalize().ok()?;
    let started =
        |record: &RunRecord| chrono::DateTime::parse_from_rfc3339(&record.started_at).ok();
    std::fs::read_dir(runs_dir)
        .ok()?
        .filter_map(|entry| {
            let run_dir = entry.ok()?.path();
            let record = RunRecord::load(&run_dir).ok()?;
            let saved_to = record.config.as_ref()?["trainer"]["checkpoint_dir"].as_str()?;
            let matches = Path::new(saved_to).canonicalize().ok()? == dir;
            (matches && record.final_step >= step).then(|| (started(&record), run_dir))
        })
        .max()
        .map(|(_, run_dir)| run_dir)
}

/// The run that wrote `checkpoint`, if known, and the training figures at it.
///
/// `run_dir` names the run. Without it, the run is looked up in `runs_dir`.
pub fn training_of(
    checkpoint: &CheckpointInfo,
    run_dir: Option<&Path>,
    runs_dir: &Path,
) -> (Option<PathBuf>, TrainingStats) {
    let step = checkpoint_step(checkpoint);
    let run_dir = match run_dir {
        Some(dir) => Some(dir.to_path_buf()),
        None => step.and_then(|step| run_of(checkpoint, step, runs_dir)),
    };
    let mut stats = TrainingStats {
        step,
        ..TrainingStats::default()
    };
    let log = (run_dir.as_ref()).and_then(|dir| std::fs::read_to_string(dir.join(STEPS_FILE)).ok());
    if let (Some(log), Some(step)) = (log, step) {
        // The last logged step at or before the checkpoint.
        let line = log
            .lines()
            .filter_map(|line| serde_json::from_str::<StepRecord>(line).ok())
            .rfind(|line| line.step <= step);
        if let Some(line) = line {
            stats.loss = Some(line.loss).filter(|loss| loss.is_finite());
            stats.learning_rate = Some(line.learning_rate);
        }
    }
    (run_dir, stats)
}

#[cfg(test)]
mod tests {
    use super::super::scratch::Scratch;
    use super::super::select::scan_checkpoints;
    use super::*;
    use crate::run_record::RunProgress;
    use std::fs;

    /// Writes a checkpoint of `step` steps into `dir`.
    fn checkpoint(dir: &Path, step: usize) -> CheckpointInfo {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join(format!("m_step_{step}.safetensors")), b"x").unwrap();
        let meta = serde_json::json!({
            "step": step, "timestamp": "", "model_config_hash": "", "data_file_path": "",
            "data_file_hash": "", "checkpoint_file": "",
        });
        let meta_path = dir.join(format!("checkpoint_step_{step}.meta.json"));
        fs::write(meta_path, meta.to_string()).unwrap();
        scan_checkpoints(dir).unwrap().remove(0)
    }

    /// Writes a run of 20 steps with loss `base - step`, logged every 5 steps.
    fn run(run_dir: &Path, saved_to: Option<&Path>, base: f64) {
        fs::create_dir_all(run_dir).unwrap();
        let mut progress = RunProgress::start("run", "cpu");
        progress.final_step = 20;
        progress.config = Some(serde_json::json!({ "trainer": { "checkpoint_dir": saved_to } }));
        progress.finish(&Ok(())).write(run_dir).unwrap();
        let lines: String = [5, 10, 15, 20]
            .map(|step| {
                let loss = base - step as f64;
                let line = serde_json::json!({
                    "step": step, "loss": loss, "grad_norm": 1.0, "learning_rate": 0.5, "epoch": 0.0,
                });
                format!("{line}\n")
            })
            .concat();
        fs::write(run_dir.join(STEPS_FILE), lines).unwrap();
    }

    #[test]
    fn figures_come_from_the_run_that_saved_the_checkpoint() {
        let root = Scratch::new();
        let (ckpt, runs) = (root.path().join("ckpt"), root.path().join("runs"));
        let info = checkpoint(&ckpt, 12);
        run(&runs.join("1"), Some(&ckpt), 100.0);
        run(&runs.join("2"), Some(&root.path().join("other")), 200.0);
        run(&runs.join("3"), None, 300.0);

        let (dir, stats) = training_of(&info, None, &runs);
        assert_eq!(dir, Some(runs.join("1")));
        let want = TrainingStats {
            loss: Some(90.0),
            step: Some(12),
            learning_rate: Some(0.5),
        };
        assert_eq!(stats, want);

        // A named run wins over the lookup.
        let (_, stats) = training_of(&info, Some(&runs.join("3")), &runs);
        assert_eq!(stats.loss, Some(290.0));
    }

    #[test]
    fn a_checkpoint_without_a_known_run_reports_only_its_step() {
        let root = Scratch::new();
        let runs = root.path().join("runs");
        let info = checkpoint(&root.path().join("ckpt"), 12);
        run(&runs.join("3"), None, 300.0);
        let (dir, stats) = training_of(&info, None, &runs);
        assert_eq!(dir, None);
        assert_eq!((stats.step, stats.loss), (Some(12), None));
    }
}
