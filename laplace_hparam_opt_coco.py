"""
Bayesian hyperparameter optimization for Laplace KFAC on COCO-people.

Optimizes: lr, weight_decay, prior_precision, temperature
Fixed: num_epochs, batch_size, freeze_backbone, subsample, n_samples_predict

Evaluates on the COCO-people validation set.
Rejects trials where CRPS is NaN.

Usage:
    CUDA_VISIBLE_DEVICES=0 python laplace_hparam_opt_coco.py --n-trials 40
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

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_CONFIG = PROJECT_ROOT / "configs" / "coco-people" / "laplace_kfac.yaml"
TEMP_CONFIG_DIR = PROJECT_ROOT / "bo_configs_coco"
CHECKPOINT_BASE = PROJECT_ROOT / "checkpoints" / "coco-people"
EVAL_LOG_BASE = PROJECT_ROOT / "bo_eval_logs_coco"
LOG_FILE = PROJECT_ROOT / "laplace_coco_output.log"
PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)


def load_base_config() -> dict:
    with open(BASE_CONFIG) as f:
        return yaml.safe_load(f)


def make_trial_config(
    base_config: dict,
    trial_id: int,
    lr: float,
    weight_decay: float,
    prior_precision: float,
    temperature: float,
) -> tuple[Path, str]:
    config = copy.deepcopy(base_config)
    experiment_name = f"laplace-bo-trial-{trial_id}"
    config["experiment_name"] = experiment_name

    training = config["training"]
    training["optimizer"]["kwargs"]["lr"] = lr
    training["optimizer"]["kwargs"]["weight_decay"] = weight_decay
    training["lr_scheduler"]["kwargs"]["T_max"] = training["num_epochs"]

    laplace = training["laplace"]
    laplace["prior_precision"] = prior_precision
    laplace["temperature"] = temperature

    TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = TEMP_CONFIG_DIR / f"laplace_trial_{trial_id}.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path, experiment_name


def run_training(config_path: Path) -> tuple[bool, bool]:
    cmd = [
        PYTHON_BIN,
        "-m",
        "deep_uncertainty.training.train_model",
        "--config",
        str(config_path),
    ]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)

    output = result.stdout + result.stderr
    diverged = "nan" in output.lower() and ("loss" in output.lower() or "diverge" in output.lower())

    if result.returncode != 0:
        print(f"[TRAIN STDERR]\n{result.stderr[-2000:]}")
        return False, diverged
    return True, diverged


def evaluate_on_val(config_path: Path, chkp_path: Path) -> dict:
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
        precision=config.precision,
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
    lr: float,
    weight_decay: float,
    prior_precision: float,
    temperature: float,
    status: str,
    val_mae,
    val_crps,
    diverged: bool,
    reason: str | None = None,
) -> None:
    with open(LOG_FILE, "a") as f:
        f.write(
            f"trial={trial_id} status={status} "
            f"lr={lr:.6e} wd={weight_decay:.6e} "
            f"prior_prec={prior_precision:.4f} temp={temperature:.4f} "
            f"val_mae={val_mae} crps={val_crps} diverged={diverged}"
        )
        if reason is not None:
            f.write(f" reason={reason}")
        f.write("\n")


def _cleanup_trial(config_path: Path, chkp_dir: Path):
    if config_path.exists():
        config_path.unlink()
    if chkp_dir.exists():
        shutil.rmtree(chkp_dir)


def objective(trial: optuna.Trial, base_config: dict, best_state: dict) -> float:
    lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    prior_precision = trial.suggest_float("prior_precision", 0.01, 100.0, log=True)
    temperature = trial.suggest_float("temperature", 0.01, 5.0, log=True)

    trial_id = trial.number
    print(
        f"\n{'='*60}\n"
        f"Trial {trial_id}: lr={lr:.6e}, wd={weight_decay:.6e}, "
        f"prior_prec={prior_precision:.4f}, temp={temperature:.4f}\n"
        f"{'='*60}"
    )

    config_path, experiment_name = make_trial_config(
        base_config, trial_id, lr, weight_decay, prior_precision, temperature,
    )
    snake_name = experiment_name.replace("-", "_")
    chkp_dir = CHECKPOINT_BASE / snake_name / "version_0"
    chkp_path = chkp_dir / "last.ckpt"

    log_kwargs = dict(
        trial_id=trial_id,
        lr=lr,
        weight_decay=weight_decay,
        prior_precision=prior_precision,
        temperature=temperature,
    )

    success, diverged = run_training(config_path)
    if not success or not chkp_path.exists():
        print(f"Trial {trial_id}: Training failed or checkpoint not found.")
        log_trial_result(
            **log_kwargs,
            status="train_fail",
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
        print(f"Trial {trial_id}: CRPS is {val_crps} — rejecting.")
        log_trial_result(
            **log_kwargs, status="reject_bad_crps",
            val_mae=val_mae, val_crps=val_crps, diverged=diverged, reason="bad_crps",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    if _is_bad(val_mae):
        print(f"Trial {trial_id}: val_mae is {val_mae} — rejecting.")
        log_trial_result(
            **log_kwargs, status="reject_bad_mae",
            val_mae=val_mae, val_crps=val_crps, diverged=diverged, reason="bad_mae",
        )
        _cleanup_trial(config_path, chkp_dir)
        return float("inf")

    print(f"Trial {trial_id}: val_mae={val_mae:.6f}, crps={val_crps:.6f}")

    EVAL_LOG_BASE.mkdir(parents=True, exist_ok=True)
    trial_log_dir = EVAL_LOG_BASE / f"laplace_trial_{trial_id}"
    trial_log_dir.mkdir(parents=True, exist_ok=True)
    with open(trial_log_dir / "val_metrics.yaml", "w") as f:
        yaml.dump(metrics, f)
    with open(trial_log_dir / "hparams.yaml", "w") as f:
        yaml.dump(
            {
                "lr": lr, "weight_decay": weight_decay,
                "prior_precision": prior_precision,
                "temperature": temperature,
            },
            f,
        )

    if val_mae < best_state["val_mae"]:
        print(f"Trial {trial_id}: NEW BEST (val_mae={val_mae:.6f}, prev={best_state['val_mae']:.6f})")
        old_config = best_state.get("config_path")
        old_chkp = best_state.get("chkp_dir")
        if old_config is not None:
            _cleanup_trial(old_config, old_chkp)
        best_state["val_mae"] = val_mae
        best_state["config_path"] = config_path
        best_state["chkp_dir"] = chkp_dir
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
    parser = argparse.ArgumentParser(description="Bayesian HPO for Laplace KFAC on COCO-people")
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--study-name", type=str, default="laplace_kfac_coco_bo")
    args = parser.parse_args()

    base_config = load_base_config()

    tpe = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(study_name=args.study_name, sampler=tpe, direction="minimize")

    study.enqueue_trial({
        "lr": 1e-4, "weight_decay": 1e-3, "prior_precision": 1.0, "temperature": 1.0,
    })
    study.enqueue_trial({
        "lr": 5e-4, "weight_decay": 1e-4, "prior_precision": 10.0, "temperature": 0.5,
    })
    study.enqueue_trial({
        "lr": 2e-4, "weight_decay": 1e-3, "prior_precision": 0.1, "temperature": 1.0,
    })

    best_state = {"val_mae": float("inf"), "config_path": None, "chkp_dir": None}
    study.optimize(
        lambda trial: objective(trial, base_config, best_state),
        n_trials=args.n_trials,
    )

    print("\n" + "=" * 60)
    print("BAYESIAN OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Best val_mae: {study.best_value:.6f}")
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best = study.best_params
    best_config_path, _ = make_trial_config(
        base_config, trial_id=-1,
        lr=best["lr"],
        weight_decay=best["weight_decay"],
        prior_precision=best["prior_precision"],
        temperature=best["temperature"],
    )
    final_path = PROJECT_ROOT / "laplace_coco_best_config.yaml"
    shutil.copy(best_config_path, final_path)
    with open(final_path) as f:
        best_cfg = yaml.safe_load(f)
    best_cfg["experiment_name"] = "laplace-kfac-coco-best"
    with open(final_path, "w") as f:
        yaml.dump(best_cfg, f)

    print(f"\nBest config saved to: {final_path}")

    print(f"\n{'Trial':>6} | {'lr':>10} | {'wd':>10} | {'prior_prec':>10} | {'temp':>8} | {'val_mae':>10}")
    print("-" * 65)
    for t in study.trials:
        if t.value is not None and t.value < float("inf"):
            print(
                f"{t.number:>6} | {t.params['lr']:>10.6e} | "
                f"{t.params['weight_decay']:>10.6e} | "
                f"{t.params['prior_precision']:>10.4f} | "
                f"{t.params['temperature']:>8.4f} | {t.value:>10.6f}"
            )


if __name__ == "__main__":
    main()
