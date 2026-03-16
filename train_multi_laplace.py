"""Train 5 individual Laplace KFAC members, then evaluate as a multi-Laplace ensemble.

Usage:
    # Length-of-stay (tabular)
    python train_multi_laplace.py --config deep_uncertainty/training/multi_laplace_train_config.yaml
    # Coco-people (image)
    CUDA_VISIBLE_DEVICES=0 python train_multi_laplace.py --config configs/coco-people/multi_laplace.yaml
    # Amazon reviews (text)
    CUDA_VISIBLE_DEVICES=0 python train_multi_laplace.py --config configs/reviews/multi_laplace.yaml
    # Eval only (e.g. after training)
    python train_multi_laplace.py --config configs/reviews/multi_laplace.yaml --eval-only
"""

import argparse
import math
from pathlib import Path

import lightning as L
import torch
import yaml

from deep_uncertainty.utils.configs import TrainingConfig
from deep_uncertainty.utils.experiment_utils import (
    fix_random_seed,
    get_chkp_callbacks,
    get_datamodule,
    get_model,
)
from deep_uncertainty.models.ensembles import MultiLaplaceMixtureNN
from deep_uncertainty.models.bayesian_uq.laplace_kfac_nn import DoublePoissonKfacLaplaceNN

PROJECT_ROOT = Path(__file__).resolve().parent
SEEDS = [1998, 2024, 42, 7, 314]
N_SAMPLES_ENSEMBLE = 100

DATASET_RESULTS_DIR = {
    "coco_people": "coco-people",
    "coco-people": "coco-people",
    "reviews": "reviews",
    "../length-of-stay/length_of_stay.npz": "length-of-stay",
}


def _results_subdir(config: TrainingConfig) -> str:
    spec = str(config.dataset_spec)
    return DATASET_RESULTS_DIR.get(spec, spec.replace("/", "_"))


def train_member(config: TrainingConfig, seed: int, member_idx: int) -> Path:
    """Train a single Laplace KFAC member and return path to its checkpoint."""
    fix_random_seed(seed)
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)

    model = get_model(config)
    chkp_dir = config.chkp_dir / f"multi_laplace_member_{member_idx}" / "version_0"
    chkp_callbacks = get_chkp_callbacks(chkp_dir, config.chkp_freq)

    trainer = L.Trainer(
        accelerator=config.accelerator_type.value,
        min_epochs=config.num_epochs,
        max_epochs=config.num_epochs,
        log_every_n_steps=5,
        check_val_every_n_epoch=max(1, math.ceil(config.num_epochs / 200)),
        enable_model_summary=False,
        callbacks=chkp_callbacks,
        logger=False,
        precision=config.precision,
        accumulate_grad_batches=config.accumulate_grad_batches,
    )
    trainer.fit(model=model, datamodule=datamodule)

    chkp_path = chkp_dir / "last.ckpt"
    if hasattr(model, "laplace") and model.laplace is not None:
        trainer.save_checkpoint(str(chkp_path))

    return chkp_path


def evaluate_ensemble(member_paths: list[Path], config: TrainingConfig):
    """Load all members and evaluate as a multi-Laplace ensemble on CPU."""
    members = []
    for i, p in enumerate(member_paths):
        member = DoublePoissonKfacLaplaceNN.load_from_checkpoint(
            str(p), weights_only=False, map_location="cpu",
        )
        member.eval()
        members.append(member)
        print(f"  Loaded member {i}: laplace={member.laplace is not None}")

    ensemble = MultiLaplaceMixtureNN(members=members, n_samples=N_SAMPLES_ENSEMBLE)

    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)
    datamodule.setup(stage="test")

    evaluator = L.Trainer(
        accelerator="cpu",
        enable_model_summary=False,
        enable_progress_bar=True,
        logger=False,
        devices=1,
        num_nodes=1,
    )
    metrics = evaluator.test(model=ensemble, datamodule=datamodule)[0]

    results_dir = PROJECT_ROOT / "results" / _results_subdir(config) / "multi_laplace_kfac"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "test_metrics.yaml", "w") as f:
        yaml.dump(metrics, f)
    print(f"Results saved to {results_dir / 'test_metrics.yaml'}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train multi-Laplace KFAC ensemble")
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    parser.add_argument("--eval-only", action="store_true", help="Skip training, evaluate existing checkpoints")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    config = TrainingConfig.from_yaml(args.config)

    print("=" * 60)
    print("Multi-Laplace KFAC Ensemble")
    print(f"  Config: {args.config}")
    print(f"  Dataset: {config.dataset_spec}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Members: {len(SEEDS)}")
    print(f"  Seeds: {SEEDS}")
    print(f"  Checkpoint dir: {config.chkp_dir}")
    print("=" * 60)

    member_paths = []
    for i, seed in enumerate(SEEDS):
        chkp_dir = config.chkp_dir / f"multi_laplace_member_{i}" / "version_0"
        chkp_path = chkp_dir / "last.ckpt"

        if args.eval_only:
            if not chkp_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {chkp_path}")
            member_paths.append(chkp_path)
        else:
            print(f"\n--- Training member {i} (seed={seed}) ---")
            chkp_path = train_member(config, seed, i)
            member_paths.append(chkp_path)

    print("\n" + "=" * 60)
    print("Evaluating Multi-Laplace Ensemble on TEST set")
    print("=" * 60)
    metrics = evaluate_ensemble(member_paths, config)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    mae = metrics.get("mae", metrics.get("test_mae", float("inf")))
    crps = metrics.get("crps", float("inf"))
    print(f"\nMAE = {mae:.4f}, CRPS = {crps:.4f}")


if __name__ == "__main__":
    main()
