"""
Bayesian hyperparameter optimization for HMC/NUTS via hamiltorch.

Optimizes: step_size, num_steps_per_sample, prior_std, num_samples
Fixed: sampler, burn, thin

Evaluates on the validation set from length_of_stay.npz.
Rejects trials where CRPS is NaN.

Usage:
    CUDA_VISIBLE_DEVICES=1 python hmc_hparam_opt.py --n-trials 40
    CUDA_VISIBLE_DEVICES=1 python hmc_hparam_opt.py --sampler hmc --n-trials 40
"""

import argparse
import copy
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import optuna
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
HMC_BASE_CONFIG = PROJECT_ROOT / "deep_uncertainty" / "training" / "hmc_train_config.yaml"
TEMP_CONFIG_DIR = PROJECT_ROOT / "bo_configs"
CHECKPOINT_BASE = PROJECT_ROOT / "checkpoints"
EVAL_LOG_BASE = PROJECT_ROOT / "bo_eval_logs"
HMC_LOG_FILE = PROJECT_ROOT / "hmc_output.log"
# Use the currently running interpreter by default so installed deps match.
# You can override with PYTHON_BIN=/path/to/python if needed.
PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)


def load_base_config() -> dict:
    with open(HMC_BASE_CONFIG) as f:
        return yaml.safe_load(f)


def make_trial_config(
    base_config: dict,
    trial_id: int,
    step_size: float,
    num_steps_per_sample: int,
    prior_std: float,
    sampler: str,
    num_samples: int | None = None,
) -> tuple[Path, str]:
    config = copy.deepcopy(base_config)
    experiment_name = f"hmc-bo-trial-{trial_id}"
    config["experiment_name"] = experiment_name

    hmc = config["training"]["hmc"]
    hmc["step_size"] = step_size
    hmc["num_steps_per_sample"] = num_steps_per_sample
    hmc["prior_std"] = prior_std
    hmc["sampler"] = sampler
    if num_samples is not None:
        hmc["num_samples"] = num_samples

    TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = TEMP_CONFIG_DIR / f"hmc_trial_{trial_id}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path, experiment_name


def run_training(config_path: Path) -> tuple[bool, bool]:
    """Run HMC training via subprocess.

    Returns (success, diverged).
    """
    cmd = [
        PYTHON_BIN,
        "-m",
        "deep_uncertainty.training.train_model",
        "--config",
        str(config_path),
    ]
    env = os.environ.copy()
    # Avoid picking up incompatible user-level site-packages (e.g. ~/.local)
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)

    output = result.stdout + result.stderr
    diverged = "nan" in output.lower() and ("log_prob" in output.lower() or "diverge" in output.lower())

    if result.returncode != 0:
        print(f"[TRAIN STDERR]\n{result.stderr[-2000:]}")
        return False, diverged
    return True, diverged


def evaluate_on_val(config_path: Path, chkp_path: Path) -> dict:
    """Load a trained model from checkpoint and evaluate on the validation set."""
    import lightning as L

    from deep_uncertainty.utils.configs import TrainingConfig
    from deep_uncertainty.utils.experiment_utils import get_datamodule, get_model

    config = TrainingConfig.from_yaml(config_path)
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)

    initializer = get_model(config, return_initializer=True)[1]
    model = initializer.load_from_checkpoint(str(chkp_path), weights_only=False)

    evaluator = L.Trainer(
        accelerator=config.accelerator_type.value,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        devices=1,
        num_nodes=1,
    )

    datamodule.setup(stage="fit")
    val_loader = datamodule.val_dataloader()
    metrics = evaluator.test(model=model, dataloaders=val_loader)[0]
    return metrics


def _is_bad(val):
    return val is None or math.isnan(val) or math.isinf(val)


def log_trial_result(
    *,
    trial_id: int,
    step_size: float,
    num_steps_per_sample: int,
    prior_std: float,
    sampler: str,
    status: str,
    val_mae,
    val_crps,
    diverged: bool,
    num_samples: int = 1000,
    reason: str | None = None,
) -> None:
    """Append a human-readable summary of a trial to hmc_output.log."""
    with open(HMC_LOG_FILE, "a") as f:
        f.write(
            f"trial={trial_id} "
            f"sampler={sampler} "
            f"status={status} "
            f"step_size={step_size:.6e} "
            f"L={num_steps_per_sample} "
            f"prior_std={prior_std:.6f} "
            f"n_samples={num_samples} "
            f"val_mae={val_mae} "
            f"crps={val_crps} "
            f"diverged={diverged}"
        )
        if reason is not None:
            f.write(f" reason={reason}")
        f.write("\n")


def _cleanup_trial(config_path: Path, chkp_dir: Path):
    """Remove a trial's config file and entire checkpoint directory."""
    if config_path.exists():
        config_path.unlink()
    if chkp_dir.exists():
        shutil.rmtree(chkp_dir)


def objective(
    trial: optuna.Trial, base_config: dict, sampler: str, best_state: dict
) -> float:
    step_size = trial.suggest_float("step_size", 1e-5, 5e-4, log=True)
    num_steps_per_sample = trial.suggest_int("num_steps_per_sample", 10, 50)
    prior_std = trial.suggest_float("prior_std", 0.01, 2.0, log=True)
    num_samples = trial.suggest_categorical("num_samples", [3000, 5000, 8000])

    trial_id = trial.number
    print(
        f"\n{'='*60}\n"
        f"Trial {trial_id}: step_size={step_size:.6e}, "
        f"L={num_steps_per_sample}, prior_std={prior_std:.4f}, "
        f"num_samples={num_samples}\n"
        f"{'='*60}"
    )

    config_path, experiment_name = make_trial_config(
        base_config, trial_id, step_size, num_steps_per_sample, prior_std, sampler,
        num_samples=num_samples,
    )
    snake_name = experiment_name.replace("-", "_")
    chkp_dir = CHECKPOINT_BASE / snake_name / "version_0"
    chkp_path = chkp_dir / "last.ckpt"

    log_kwargs = dict(
        trial_id=trial_id,
        step_size=step_size,
        num_steps_per_sample=num_steps_per_sample,
        prior_std=prior_std,
        sampler=sampler,
        num_samples=num_samples,
    )

    success, diverged = run_training(config_path)
    if not success or not chkp_path.exists():
        print(f"Trial {trial_id}: Training failed or checkpoint not found.")
        log_trial_result(
            **log_kwargs,
            status="train_fail_or_missing_ckpt",
            val_mae=float("inf"),
            val_crps=float("nan"),
            diverged=diverged,
            reason="training_failed_or_checkpoint_missing",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    try:
        metrics = evaluate_on_val(config_path, chkp_path)
    except Exception as e:
        print(f"Trial {trial_id}: Evaluation failed: {e}")
        log_trial_result(
            **log_kwargs,
            status="eval_fail",
            val_mae=float("inf"),
            val_crps=float("nan"),
            diverged=diverged,
            reason=f"eval_error:{e}",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    val_mae = metrics.get("test_mae", float("inf"))
    val_crps = metrics.get("crps", float("nan"))

    if _is_bad(val_crps):
        print(f"Trial {trial_id}: CRPS is {val_crps} — rejecting trial.")
        log_trial_result(
            **log_kwargs, status="reject_bad_crps",
            val_mae=val_mae, val_crps=val_crps, diverged=diverged, reason="bad_crps",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    if _is_bad(val_mae):
        print(f"Trial {trial_id}: val_mae is {val_mae} — rejecting trial.")
        log_trial_result(
            **log_kwargs, status="reject_bad_val_mae",
            val_mae=val_mae, val_crps=val_crps, diverged=diverged, reason="bad_val_mae",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    print(f"Trial {trial_id}: val_mae={val_mae:.6f}, crps={val_crps:.6f}")

    EVAL_LOG_BASE.mkdir(parents=True, exist_ok=True)
    trial_log_dir = EVAL_LOG_BASE / f"hmc_trial_{trial_id}"
    trial_log_dir.mkdir(parents=True, exist_ok=True)
    with open(trial_log_dir / "val_metrics.yaml", "w") as f:
        yaml.dump(metrics, f)
    hparams = {
        "step_size": step_size,
        "num_steps_per_sample": num_steps_per_sample,
        "prior_std": prior_std,
        "sampler": sampler,
    }
    with open(trial_log_dir / "hparams.yaml", "w") as f:
        yaml.dump(hparams, f)

    if val_mae < best_state["val_mae"]:
        print(f"Trial {trial_id}: NEW BEST (val_mae={val_mae:.6f}, prev={best_state['val_mae']:.6f})")
        old_config = best_state.get("config_path")
        old_chkp = best_state.get("chkp_dir")
        if old_config is not None:
            _cleanup_trial(old_config, old_chkp)
        best_state["val_mae"] = val_mae
        best_state["config_path"] = config_path
        best_state["chkp_dir"] = chkp_dir
        # Keep only last.ckpt, remove epoch checkpoints
        for ckpt in chkp_dir.glob("epoch=*.ckpt"):
            ckpt.unlink()
    else:
        _cleanup_trial(config_path, chkp_dir)

    log_trial_result(
        **log_kwargs,
        status="ok",
        val_mae=val_mae,
        val_crps=val_crps,
        diverged=diverged,
    )

    return val_mae


def main():
    parser = argparse.ArgumentParser(description="Bayesian HPO for HMC/NUTS")
    parser.add_argument("--sampler", type=str, choices=["hmc", "nuts"], default="hmc")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--study-name", type=str, default=None)
    args = parser.parse_args()

    sampler = args.sampler
    study_name = args.study_name or f"{sampler}_bo"
    base_config = load_base_config()
    base_config["training"]["hmc"]["sampler"] = sampler

    tpe = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(study_name=study_name, sampler=tpe, direction="minimize")

    # Seed with best HMC configs from prior runs (val_mae 0.53-0.57 with 1000 samples).
    # Test with more samples to improve posterior coverage.
    study.enqueue_trial(
        {"step_size": 4.88e-5, "num_steps_per_sample": 30, "prior_std": 0.039, "num_samples": 5000}
    )
    study.enqueue_trial(
        {"step_size": 6.56e-5, "num_steps_per_sample": 24, "prior_std": 0.020, "num_samples": 5000}
    )
    study.enqueue_trial(
        {"step_size": 4.88e-5, "num_steps_per_sample": 30, "prior_std": 0.039, "num_samples": 8000}
    )
    study.enqueue_trial(
        {"step_size": 3.76e-5, "num_steps_per_sample": 31, "prior_std": 0.073, "num_samples": 5000}
    )
    study.enqueue_trial(
        {"step_size": 6.56e-5, "num_steps_per_sample": 24, "prior_std": 0.020, "num_samples": 8000}
    )

    best_state = {"val_mae": float("inf"), "config_path": None, "chkp_dir": None}
    study.optimize(
        lambda trial: objective(trial, base_config, sampler, best_state),
        n_trials=args.n_trials,
    )

    print("\n" + "=" * 60)
    print("BAYESIAN OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Sampler: {sampler.upper()}")
    print(f"Best val_mae: {study.best_value:.6f}")
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best = study.best_params
    best_config_path, _ = make_trial_config(
        base_config,
        trial_id=-1,
        step_size=best["step_size"],
        num_steps_per_sample=best["num_steps_per_sample"],
        prior_std=best["prior_std"],
        sampler=sampler,
        num_samples=best.get("num_samples"),
    )
    final_path = PROJECT_ROOT / f"{sampler}_best_config.yaml"
    shutil.copy(best_config_path, final_path)
    with open(final_path) as f:
        best_cfg = yaml.safe_load(f)
    best_cfg["experiment_name"] = f"{sampler}-best"
    with open(final_path, "w") as f:
        yaml.dump(best_cfg, f)

    print(f"\nBest config saved to: {final_path}")

    print(f"\n{'Trial':>6} | {'step_size':>12} | {'L':>4} | {'prior_std':>10} | {'n_samples':>9} | {'val_mae':>10}")
    print("-" * 70)
    for t in study.trials:
        if t.value is not None and t.value < float("inf"):
            print(
                f"{t.number:>6} | {t.params['step_size']:>12.6e} | "
                f"{t.params['num_steps_per_sample']:>4} | "
                f"{t.params['prior_std']:>10.4f} | "
                f"{t.params.get('num_samples', 'N/A'):>9} | {t.value:>10.6f}"
            )


if __name__ == "__main__":
    main()
