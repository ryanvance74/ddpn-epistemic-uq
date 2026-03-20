"""
Bayesian hyperparameter optimization for SGLD head-only (freeze backbone, init from DDPN).

Optimizes: lr, temperature (SGLD build_params)
Requires pretrained DDPN at chkp/coco-people/ddpn/version_0/best_loss.ckpt

Usage:
    # Ensure DDPN is trained first:
    python -m deep_uncertainty.training.train_model --config configs/coco-people/ddpn.yaml

    # Run HPO (50 trials):
    CUDA_VISIBLE_DEVICES=0 python bayesian_hparam_opt_sgld_head_coco.py --n-trials 50
"""

import argparse
import copy
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import optuna
import yaml


# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
SGLD_HEAD_BASE_CONFIG = PROJECT_ROOT / "configs" / "coco-people" / "sgld_head_only.yaml"
TEMP_CONFIG_DIR = PROJECT_ROOT / "bo_configs_coco"
EVAL_LOG_BASE = PROJECT_ROOT / "bo_eval_logs_coco"
PYTHON_BIN = sys.executable


def load_base_config() -> dict:
    """Load the SGLD head-only base config."""
    with open(SGLD_HEAD_BASE_CONFIG) as f:
        return yaml.safe_load(f)


def make_trial_config(
    base_config: dict,
    trial_id: int,
    lr: float,
    temperature: float,
) -> tuple[Path, str]:
    """Create a trial-specific YAML config and return (config_path, experiment_name)."""
    config = copy.deepcopy(base_config)
    experiment_name = f"sgld_head_only_bo-trial-{trial_id}"
    config["experiment_name"] = experiment_name
    config["training"]["mcmc"]["build_params"]["lr"] = lr
    config["training"]["mcmc"]["build_params"]["temperature"] = temperature
    # HPO uses num_trials=1, always load from version_0
    config["training"]["mcmc"]["init_from_checkpoint"] = "chkp/coco-people/ddpn/version_0/best_loss.ckpt"
    config["evaluation"]["num_trials"] = 1

    TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = TEMP_CONFIG_DIR / f"sgld_head_trial_{trial_id}.yaml"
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
    Returns a dict of metric names → values (test_rmse, test_mae, crps, mp).
    """
    import lightning as L

    from deep_uncertainty.utils.configs import TrainingConfig
    from deep_uncertainty.utils.experiment_utils import get_datamodule, get_model

    config = TrainingConfig.from_yaml(config_path)
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)

    _, initializer = get_model(config, return_initializer=True)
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


def objective(trial: optuna.Trial, base_config: dict) -> float:
    """Optuna objective: train with sampled hyperparameters, evaluate on val set."""

    lr = trial.suggest_float("lr", 1e-8, 1e-4, log=True)
    temperature = trial.suggest_float("temperature", 0.0001, 1.4)

    trial_id = trial.number
    print(f"\n{'='*60}\nTrial {trial_id}: lr={lr:.6e}, temperature={temperature:.4f}\n{'='*60}")

    config_path, experiment_name = make_trial_config(base_config, trial_id, lr, temperature)

    chkp_dir = PROJECT_ROOT / base_config["training"]["chkp_dir"] / experiment_name / "version_0"
    chkp_path = chkp_dir / "last.ckpt"

    success, diverged = run_training(config_path)
    if diverged:
        print(f"Trial {trial_id}: Chain diverged (NaN in weights) — skipping evaluation.")
        return float("inf")
    if not success or not chkp_path.exists():
        print(f"Trial {trial_id}: Training failed or checkpoint not found at {chkp_path}.")
        return float("inf")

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

    EVAL_LOG_BASE.mkdir(parents=True, exist_ok=True)
    trial_log_dir = EVAL_LOG_BASE / f"sgld_head_trial_{trial_id}"
    trial_log_dir.mkdir(parents=True, exist_ok=True)
    with open(trial_log_dir / "val_metrics.yaml", "w") as f:
        yaml.dump(metrics, f)
    with open(trial_log_dir / "hparams.yaml", "w") as f:
        yaml.dump({"lr": lr, "temperature": temperature}, f)

    if chkp_dir.exists():
        for ckpt in chkp_dir.glob("epoch=*.ckpt"):
            ckpt.unlink()

    return val_mae


def main():
    parser = argparse.ArgumentParser(description="Bayesian HPO for SGLD head-only (freeze backbone)")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of BO trials")
    parser.add_argument("--study-name", type=str, default="sgld_head_bo", help="Optuna study name")
    args = parser.parse_args()

    base_config = load_base_config()

    ddpn_ckpt = PROJECT_ROOT / "chkp" / "coco-people" / "ddpn" / "version_0" / "best_loss.ckpt"
    if not ddpn_ckpt.exists():
        print(f"ERROR: DDPN checkpoint not found at {ddpn_ckpt}")
        print("Train DDPN first: python -m deep_uncertainty.training.train_model --config configs/coco-people/ddpn.yaml")
        sys.exit(1)

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(study_name=args.study_name, sampler=sampler, direction="minimize")

    build = base_config["training"]["mcmc"]["build_params"]
    study.enqueue_trial({"lr": build["lr"], "temperature": build["temperature"]})

    study.optimize(
        lambda trial: objective(trial, base_config),
        n_trials=args.n_trials,
    )

    print("\n" + "=" * 60)
    print("BAYESIAN OPTIMIZATION COMPLETE (SGLD head-only)")
    print("=" * 60)
    print(f"Best val_mae: {study.best_value:.6f}")
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best = study.best_params
    best_config_path, _ = make_trial_config(base_config, trial_id=-1, lr=best["lr"], temperature=best["temperature"])
    final_path = PROJECT_ROOT / "sgld_head_best_config.yaml"
    shutil.copy(best_config_path, final_path)
    with open(final_path) as f:
        best_cfg = yaml.safe_load(f)
    best_cfg["experiment_name"] = "sgld_head_only-best"
    with open(final_path, "w") as f:
        yaml.dump(best_cfg, f)

    print(f"\nBest config saved to: {final_path}")

    print(f"\n{'Trial':>6} | {'lr':>12} | {'temperature':>12} | {'val_mae':>10}")
    print("-" * 50)
    for t in study.trials:
        if t.value is not None and t.value < float("inf"):
            print(f"{t.number:>6} | {t.params['lr']:>12.6e} | {t.params['temperature']:>12.4f} | {t.value:>10.6f}")


if __name__ == "__main__":
    main()
