"""
Bayesian hyperparameter optimization for SGMCMC (SGHMC or SGLD) training.

SGHMC optimizes: lr, alpha, temperature
SGLD optimizes: lr, temperature
Evaluates on the validation set from length_of_stay.npz.

Usage:
    # SGHMC (default):
    CUDA_VISIBLE_DEVICES=0 python bayesian_hparam_opt.py --n-trials 50

    # SGLD:
    CUDA_VISIBLE_DEVICES=0 python bayesian_hparam_opt.py --method sgld --n-trials 50
"""

import argparse
import copy
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml


# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
SGHMC_BASE_CONFIG = PROJECT_ROOT / "sghmc_best_config_2.yaml"
SGLD_BASE_CONFIG = PROJECT_ROOT / "deep_uncertainty" / "training" / "sgld_train_config.yaml"
TEMP_CONFIG_DIR = PROJECT_ROOT / "bo_configs"
CHECKPOINT_BASE = PROJECT_ROOT / "checkpoints"
EVAL_LOG_BASE = PROJECT_ROOT / "bo_eval_logs"
PYTHON_BIN = "/home/ra-ugrad/anaconda3/envs/bayesian_uq/bin/python"


def load_base_config(method: str) -> dict:
    """Load the base training config as a dict. method is 'sghmc' or 'sgld'."""
    path = SGHMC_BASE_CONFIG if method == "sghmc" else SGLD_BASE_CONFIG
    with open(path) as f:
        return yaml.safe_load(f)


def make_trial_config(
    base_config: dict,
    trial_id: int,
    method: str,
    lr: float,
    temperature: float,
    alpha: float | None = None,
) -> tuple[Path, str]:
    """Create a trial-specific YAML config and return (config_path, experiment_name)."""
    config = copy.deepcopy(base_config)
    prefix = "sghmc" if method == "sghmc" else "sgld"
    experiment_name = f"{prefix}-bo-trial-{trial_id}"
    config["experiment_name"] = experiment_name
    config["training"]["mcmc"]["method"] = method

    build = config["training"]["mcmc"]["build_params"]
    build["lr"] = lr
    build["temperature"] = temperature
    if method == "sghmc":
        assert alpha is not None
        build["alpha"] = alpha

    TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = TEMP_CONFIG_DIR / f"{prefix}_trial_{trial_id}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path, experiment_name


def run_training(config_path: Path) -> tuple[bool, bool]:
    """Run the training script via subprocess.

    Returns:
        (success, diverged): success is True if training finished without error.
            diverged is True if NaN was detected in model weights (chain diverged).
    """
    cmd = [
        PYTHON_BIN,
        "-m",
        "deep_uncertainty.training.train_model",
        "--config",
        str(config_path),
    ]
    env = os.environ.copy()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)

    diverged = "NaN detected in model weights" in (result.stdout + result.stderr)

    if result.returncode != 0:
        print(f"[TRAIN STDERR]\n{result.stderr[-2000:]}")
        return False, diverged
    return True, diverged


def evaluate_on_val(config_path: Path, chkp_path: Path) -> dict:
    """
    Load a trained model from checkpoint and evaluate it on the **validation** set.

    Uses the test_step pathway (which invokes predict() → MC averaging for Bayesian models)
    but feeds it the validation dataloader so the test set stays untouched.

    Returns a dict of metric names → values (test_rmse, test_mae, crps, mp).
    """
    # Import here to avoid top-level GPU allocation before the trial starts
    import lightning as L

    from deep_uncertainty.models.discrete_regression_nn import DiscreteRegressionNN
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

    # Run test_step on the *validation* dataloader
    datamodule.setup(stage="fit")
    val_loader = datamodule.val_dataloader()
    metrics = evaluator.test(model=model, dataloaders=val_loader)[0]
    return metrics


def objective(trial: optuna.Trial, base_config: dict, method: str) -> float:
    """Optuna objective: train with sampled hyperparameters, evaluate on val set."""

    # ── Sample hyperparameters ─────────────────────────────────────────────
    lr = trial.suggest_float("lr", 1e-8, 1e-4, log=True)
    temperature = trial.suggest_float("temperature", 0.0001, 1.4)
    alpha = None
    if method == "sghmc":
        alpha = trial.suggest_float("alpha", 0.0001, 1.2, log=True)

    trial_id = trial.number
    if method == "sghmc":
        print(f"\n{'='*60}\nTrial {trial_id}: lr={lr:.6e}, alpha={alpha:.4f}, temperature={temperature:.4f}\n{'='*60}")
    else:
        print(f"\n{'='*60}\nTrial {trial_id}: lr={lr:.6e}, temperature={temperature:.4f}\n{'='*60}")

    # ── Create config ──────────────────────────────────────────────────────
    config_path, experiment_name = make_trial_config(
        base_config, trial_id, method, lr, temperature, alpha=alpha
    )
    snake_name = experiment_name.replace("-", "_")
    chkp_dir = CHECKPOINT_BASE / snake_name / "version_0"
    chkp_path = chkp_dir / "last.ckpt"

    # ── Train ──────────────────────────────────────────────────────────────
    success, diverged = run_training(config_path)
    if diverged:
        print(f"Trial {trial_id}: Chain diverged (NaN in weights) — skipping evaluation.")
        return float("inf")
    if not success or not chkp_path.exists():
        print(f"Trial {trial_id}: Training failed or checkpoint not found at {chkp_path}.")
        return float("inf")

    # ── Evaluate on validation set ─────────────────────────────────────────
    try:
        metrics = evaluate_on_val(config_path, chkp_path)
    except Exception as e:
        print(f"Trial {trial_id}: Evaluation failed: {e}")
        return float("inf")

    val_mae = metrics.get("test_mae", float("inf"))

    if val_mae is None or math.isnan(val_mae) or math.isinf(val_mae):
        print(f"Trial {trial_id}: val_mae is {val_mae} (NaN/Inf/None) — treating as failed trial.")
        val_mae = float("inf")
    else:
        print(f"Trial {trial_id}: val_mae = {val_mae}")

    # Save per-trial metrics for reference
    EVAL_LOG_BASE.mkdir(parents=True, exist_ok=True)
    prefix = "sghmc" if method == "sghmc" else "sgld"
    trial_log_dir = EVAL_LOG_BASE / f"{prefix}_trial_{trial_id}"
    trial_log_dir.mkdir(parents=True, exist_ok=True)
    with open(trial_log_dir / "val_metrics.yaml", "w") as f:
        yaml.dump(metrics, f)
    hparams = {"lr": lr, "temperature": temperature}
    if method == "sghmc":
        hparams["alpha"] = alpha
    with open(trial_log_dir / "hparams.yaml", "w") as f:
        yaml.dump(hparams, f)

    if chkp_dir.exists():
        for ckpt in chkp_dir.glob("epoch=*.ckpt"):
            ckpt.unlink()

    return val_mae


def main():
    parser = argparse.ArgumentParser(description="Bayesian HPO for SGMCMC (SGHMC or SGLD)")
    parser.add_argument("--method", type=str, choices=["sghmc", "sgld"], default="sghmc", help="SGMCMC method to optimize")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of BO trials")
    parser.add_argument("--study-name", type=str, default=None, help="Optuna study name (default: sghmc_bo or sgld_bo)")
    args = parser.parse_args()
    method = args.method
    study_name = args.study_name or f"{method}_bo"

    base_config = load_base_config(method)
    # Ensure base has correct method and build_params shape for SGLD (no alpha)
    base_config["training"]["mcmc"]["method"] = method
    if method == "sgld" and "alpha" in base_config["training"]["mcmc"]["build_params"]:
        del base_config["training"]["mcmc"]["build_params"]["alpha"]

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(study_name=study_name, sampler=sampler, direction="minimize")

    # Seed with current config values
    build = base_config["training"]["mcmc"]["build_params"]
    seed_params = {"lr": build["lr"], "temperature": build["temperature"]}
    if method == "sghmc":
        seed_params["alpha"] = build["alpha"]
    study.enqueue_trial(seed_params)

    study.optimize(
        lambda trial: objective(trial, base_config, method),
        n_trials=args.n_trials,
    )

    print("\n" + "=" * 60)
    print("BAYESIAN OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Method: {method.upper()}")
    print(f"Best val_mae: {study.best_value:.6f}")
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best = study.best_params
    best_config_path, _ = make_trial_config(
        base_config,
        trial_id=-1,
        method=method,
        lr=best["lr"],
        temperature=best["temperature"],
        alpha=best.get("alpha"),
    )
    final_path = PROJECT_ROOT / f"{method}_best_config.yaml"
    shutil.copy(best_config_path, final_path)
    with open(final_path) as f:
        best_cfg = yaml.safe_load(f)
    best_cfg["experiment_name"] = f"{method}-best"
    with open(final_path, "w") as f:
        yaml.dump(best_cfg, f)

    print(f"\nBest config saved to: {final_path}")

    # Summary table
    if method == "sghmc":
        print(f"\n{'Trial':>6} | {'lr':>12} | {'alpha':>8} | {'temperature':>12} | {'val_mae':>10}")
        print("-" * 65)
        for t in study.trials:
            if t.value is not None and t.value < float("inf"):
                print(f"{t.number:>6} | {t.params['lr']:>12.6e} | {t.params['alpha']:>8.4f} | {t.params['temperature']:>12.4f} | {t.value:>10.6f}")
    else:
        print(f"\n{'Trial':>6} | {'lr':>12} | {'temperature':>12} | {'val_mae':>10}")
        print("-" * 50)
        for t in study.trials:
            if t.value is not None and t.value < float("inf"):
                print(f"{t.number:>6} | {t.params['lr']:>12.6e} | {t.params['temperature']:>12.4f} | {t.value:>10.6f}")


if __name__ == "__main__":
    main()

