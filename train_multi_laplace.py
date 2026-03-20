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

    # Fit Laplace to existing DDPN checkpoints (no training); then evaluate ensemble.
    # DDPN checkpoints must live under <chkp_dir>/ddpn/version_{0,1,...}/ (best_loss.ckpt or last.ckpt).
    CUDA_VISIBLE_DEVICES=0 python train_multi_laplace.py --config configs/coco-people/multi_laplace.yaml --fit-laplace-from-ddpn
    # Custom DDPN directory:
    python train_multi_laplace.py --config configs/coco-people/multi_laplace.yaml --fit-laplace-from-ddpn --ddpn-chkp-dir chkp/coco-people/ddpn

    # Train 5 DDPNs from scratch with beta 1.0, then fit Laplace (two-step flow):
    CUDA_VISIBLE_DEVICES=0 python train_multi_laplace.py --config configs/coco-people/multi_laplace.yaml --train-ddpn-members
    CUDA_VISIBLE_DEVICES=0 python train_multi_laplace.py --config configs/coco-people/multi_laplace.yaml --fit-laplace-from-ddpn
"""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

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
from deep_uncertainty.models import DoublePoissonNN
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
    has_laplace = (hasattr(model, "laplace_state") and model.laplace_state is not None) or (
        hasattr(model, "laplace") and model.laplace is not None
    )
    if has_laplace:
        trainer.save_checkpoint(str(chkp_path))

    return chkp_path


def evaluate_ensemble(member_paths: list[Path], config: TrainingConfig):
    """Load all members and evaluate as a multi-Laplace ensemble."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    members = []
    for i, p in enumerate(member_paths):
        member = DoublePoissonKfacLaplaceNN.load_from_checkpoint(
            str(p), weights_only=False, map_location=device,
        )
        member.eval()
        member.to(device)
        members.append(member)
        has_laplace = (hasattr(member, "laplace_state") and member.laplace_state is not None) or (
            hasattr(member, "laplace") and member.laplace is not None
        )
        print(f"  Loaded member {i}: laplace={has_laplace}")

    ensemble = MultiLaplaceMixtureNN(members=members, n_samples=N_SAMPLES_ENSEMBLE)
    ensemble.to(device)

    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)
    datamodule.setup(stage="test")

    evaluator = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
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


def _ddpn_checkpoint_path(ddpn_chkp_dir: Path, member_idx: int) -> Path:
    """Return path to DDPN checkpoint for member (tries best_loss.ckpt then last.ckpt)."""
    version_dir = ddpn_chkp_dir / f"version_{member_idx}"
    for name in ("best_loss.ckpt", "last.ckpt"):
        p = version_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No DDPN checkpoint found for member {member_idx} in {version_dir} "
        "(looked for best_loss.ckpt, last.ckpt)"
    )


def train_ddpn_members(config: TrainingConfig, ddpn_chkp_dir: Path) -> None:
    """Train 5 DDPNs from scratch with beta 1.0, saving to ddpn_chkp_dir/version_{0,1,...}."""
    import copy
    import tempfile
    ddpn_config_dict = copy.deepcopy(config.source_dict)
    ddpn_config_dict["head_type"] = "double_poisson"
    training = ddpn_config_dict.setdefault("training", {})
    training["beta_scheduler"] = {
        "type": "cosine_annealing",
        "kwargs": {"beta_0": 1.0, "beta_1": 1.0, "last_epoch": -1},
    }
    training.pop("laplace", None)  # DDPN doesn't use Laplace
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(ddpn_config_dict, f)
        tmp_path = f.name
    try:
        ddpn_config = TrainingConfig.from_yaml(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    ddpn_config.chkp_dir = ddpn_chkp_dir
    if not Path(ddpn_config.chkp_dir).is_absolute():
        ddpn_config.chkp_dir = PROJECT_ROOT / ddpn_config.chkp_dir

    print("=" * 60)
    print("Training 5 DDPNs from scratch (beta 1.0)")
    print(f"  Dataset: {config.dataset_spec}")
    print(f"  Output dir: {ddpn_chkp_dir}")
    print(f"  Seeds: {SEEDS}")
    print("=" * 60)

    for i, seed in enumerate(SEEDS):
        fix_random_seed(seed)
        datamodule = get_datamodule(ddpn_config.dataset_type, ddpn_config.dataset_spec, ddpn_config.batch_size)
        model = get_model(ddpn_config)
        version_dir = ddpn_chkp_dir / f"version_{i}"
        version_dir.mkdir(parents=True, exist_ok=True)
        chkp_callbacks = get_chkp_callbacks(version_dir, ddpn_config.chkp_freq)
        trainer = L.Trainer(
            accelerator=ddpn_config.accelerator_type.value,
            min_epochs=ddpn_config.num_epochs,
            max_epochs=ddpn_config.num_epochs,
            log_every_n_steps=5,
            check_val_every_n_epoch=max(1, math.ceil(ddpn_config.num_epochs / 200)),
            enable_model_summary=False,
            callbacks=chkp_callbacks,
            logger=False,
            precision=ddpn_config.precision,
            accumulate_grad_batches=ddpn_config.accumulate_grad_batches,
        )
        trainer.fit(model=model, datamodule=datamodule)
        out_ckpt = version_dir / "last.ckpt"
        if not out_ckpt.exists():
            trainer.save_checkpoint(str(out_ckpt))
        print(f"  Saved DDPN member {i} to {out_ckpt}")
    print("Done training 5 DDPNs. Run --fit-laplace-from-ddpn to fit Laplace.")


def _count_ddpn_members(ddpn_chkp_dir: Path) -> int:
    """Count version_* directories that contain a checkpoint."""
    n = 0
    for i in range(20):
        try:
            _ddpn_checkpoint_path(ddpn_chkp_dir, i)
            n += 1
        except FileNotFoundError:
            break
    return n


def fit_laplace_from_ddpn_member(
    config: TrainingConfig,
    member_idx: int,
    ddpn_chkp_dir: Path,
) -> Path:
    """Load one DDPN checkpoint, fit KFAC Laplace, save Laplace checkpoint. Returns path to saved ckpt."""
    ckpt_path = _ddpn_checkpoint_path(ddpn_chkp_dir, member_idx)

    map_location = "cuda:0" if config.accelerator_type.value == "gpu" else "cpu"
    base = DoublePoissonNN.load_from_checkpoint(
        str(ckpt_path),
        map_location=map_location,
        weights_only=False,
    )

    laplace_prior = getattr(config, "laplace_prior_precision", None) or 1.0
    laplace_n_samples = getattr(config, "laplace_n_samples_predict", None) or 100
    laplace_subsample = getattr(config, "laplace_subsample", None) or 1
    laplace_temp = getattr(config, "laplace_temperature", None) or 1.0
    laplace_subset = getattr(config, "laplace_subset_of_weights", None) or "all"
    laplace_curvature = getattr(config, "laplace_curvature", None) or "diag_fisher"

    laplace_model = DoublePoissonKfacLaplaceNN(
        laplace_prior_precision=laplace_prior,
        laplace_n_samples_predict=laplace_n_samples,
        laplace_subsample=laplace_subsample,
        laplace_temperature=laplace_temp,
        laplace_subset_of_weights=laplace_subset,
        laplace_curvature=laplace_curvature,
        backbone_type=type(base.backbone),
        backbone_kwargs={
            "output_dim": base.backbone.output_dim,
            "freeze_backbone": getattr(base.backbone, "freeze_backbone", False),
        },
        optim_type=base.optim_type,
        optim_kwargs=base.optim_kwargs,
        lr_scheduler_type=base.lr_scheduler_type,
        lr_scheduler_kwargs=base.lr_scheduler_kwargs,
    )
    laplace_model.load_state_dict(base.state_dict(), strict=True)
    if config.accelerator_type.value == "gpu":
        laplace_model = laplace_model.to("cuda:0")
        # Warmup CUDA context to avoid "no current CUDA context" warning during GGN backward
        _ = torch.zeros(1, device="cuda:0").item()

    # Data for Laplace fitting (use smaller batch to avoid OOM with diag_fisher jacrev)
    laplace_dict = config.source_dict.get("training", {}).get("laplace", {})
    batch_size = laplace_dict.get("fit_batch_size") or config.batch_size
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, batch_size)

    print(f"[member {member_idx}] fitting Laplace (from {ckpt_path.name})")
    # Manually invoke the Laplace fitting hook using a minimal trainer stub.
    laplace_model.trainer = SimpleNamespace(datamodule=datamodule)
    laplace_model.on_train_end()
    print(f"[member {member_idx}] Laplace fit done")

    out_dir = config.chkp_dir / f"multi_laplace_member_{member_idx}" / "version_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / "last.ckpt"
    # Save a Lightning-compatible checkpoint with Laplace state included.
    ckpt = {"state_dict": laplace_model.state_dict()}
    # Lightning expects this key during checkpoint migration/loading.
    ckpt["pytorch-lightning_version"] = L.__version__
    try:
        # Attach Laplace-specific state so `load_from_checkpoint` can rebuild it.
        laplace_model.on_save_checkpoint(ckpt)
    except Exception:
        pass
    # If the module has hyperparameters tracked by Lightning, persist them too.
    if hasattr(laplace_model, "hparams"):
        ckpt.setdefault("hyper_parameters", laplace_model.hparams)
    torch.save(ckpt, out_ckpt)
    print(f"  Saved to {out_ckpt}")
    return out_ckpt


def main():
    parser = argparse.ArgumentParser(description="Train multi-Laplace KFAC ensemble")
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    parser.add_argument("--eval-only", action="store_true", help="Skip training, evaluate existing checkpoints")
    parser.add_argument(
        "--fit-laplace-from-ddpn",
        action="store_true",
        help="Fit Laplace to existing DDPN checkpoints (no training). DDPN dir: <chkp_dir>/ddpn by default.",
    )
    parser.add_argument(
        "--ddpn-chkp-dir",
        type=str,
        default=None,
        help="Directory with version_0, version_1, ... DDPN checkpoints (default: <chkp_dir>/ddpn)",
    )
    parser.add_argument(
        "--train-ddpn-members",
        action="store_true",
        help="Train 5 DDPNs from scratch with beta 1.0, save to <chkp_dir>/ddpn. Then run --fit-laplace-from-ddpn.",
    )
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    config = TrainingConfig.from_yaml(args.config)

    # Resolve config paths relative to project root
    if not Path(config.chkp_dir).is_absolute():
        config.chkp_dir = PROJECT_ROOT / config.chkp_dir

    train_ddpn = getattr(args, "train_ddpn_members", False)
    fit_from_ddpn = getattr(args, "fit_laplace_from_ddpn", False)
    ddpn_chkp_dir = Path(args.ddpn_chkp_dir) if args.ddpn_chkp_dir else (config.chkp_dir / "ddpn")
    if not ddpn_chkp_dir.is_absolute():
        ddpn_chkp_dir = PROJECT_ROOT / ddpn_chkp_dir

    if train_ddpn:
        train_ddpn_members(config, ddpn_chkp_dir)
        print("\nRun with --fit-laplace-from-ddpn to fit Laplace to these DDPNs.")
        return

    if fit_from_ddpn:
        n_members = _count_ddpn_members(ddpn_chkp_dir)
        print("=" * 60)
        print("Multi-Laplace KFAC: fit Laplace to existing DDPN checkpoints")
        print(f"  Config: {args.config}")
        print(f"  Dataset: {config.dataset_spec}")
        print(f"  DDPN checkpoint dir: {ddpn_chkp_dir}")
        print(f"  Members: {n_members}")
        print(f"  Laplace output dir: {config.chkp_dir}")
        print("=" * 60)
        member_paths = []
        for i in range(n_members):
            member_paths.append(fit_laplace_from_ddpn_member(config, i, ddpn_chkp_dir))
    else:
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
