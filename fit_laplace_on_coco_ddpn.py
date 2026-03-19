import math
from pathlib import Path

import lightning as L
import torch

from deep_uncertainty.utils.configs import TrainingConfig
from deep_uncertainty.utils.experiment_utils import get_datamodule
from deep_uncertainty.models import DoublePoissonNN
from deep_uncertainty.models.bayesian_uq.laplace_kfac_nn import DoublePoissonKfacLaplaceNN


PROJECT_ROOT = Path(__file__).resolve().parent

DDPN_CONFIG = PROJECT_ROOT / "configs" / "coco-people" / "ddpn.yaml"
DDPN_CHKP_DIR = PROJECT_ROOT / "chkp" / "coco-people" / "ddpn"
OUT_CHKP_DIR = PROJECT_ROOT / "chkp" / "coco-people" / "ddpn_laplace"
NUM_MEMBERS = 5 # use versions 0..2 for a 3-member ensemble


def fit_laplace_for_member(version: int) -> None:
    """Load a trained DDP-N member, fit KFAC Laplace on coco-people, and save a new checkpoint."""
    config = TrainingConfig.from_yaml(DDPN_CONFIG)
    torch.set_float32_matmul_precision("medium")

    # Use a smaller batch size for Laplace fitting to reduce memory usage.
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, batch_size=32)

    ckpt_path = DDPN_CHKP_DIR / f"version_{version}" / "best_loss.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for version {version}: {ckpt_path}")

    # PyTorch 2.6 defaults torch.load(weights_only=True), which can't unpickle custom
    # classes like our ViT backbone. Explicitly set weights_only=False so we can load
    # the full Lightning module (we trust these checkpoints).
    base = DoublePoissonNN.load_from_checkpoint(
        str(ckpt_path),
        map_location="cuda:0",
        weights_only=False,
    )

    # Construct a Laplace KFAC model with the same backbone/head hyperparameters and load weights.
    laplace_model = DoublePoissonKfacLaplaceNN(
        laplace_prior_precision=1.0,
        laplace_n_samples_predict=100,
        laplace_subsample=1,
        laplace_temperature=1.0,
        backbone_type=type(base.backbone),
        laplace_subset_of_weights="last_layer",
        backbone_kwargs={
            "output_dim": base.backbone.output_dim,
            "freeze_backbone": base.backbone.freeze_backbone,
        },
        optim_type=base.optim_type,
        optim_kwargs=base.optim_kwargs,
        lr_scheduler_type=base.lr_scheduler_type,
        lr_scheduler_kwargs=base.lr_scheduler_kwargs,
    )
    laplace_model.load_state_dict(base.state_dict(), strict=True)

    # Run one "epoch" with 0 batches so the trainer attaches the model and runs
    # on_train_end (Laplace fit). Then we can save the checkpoint.
    trainer = L.Trainer(
        accelerator="cuda",
        devices=1,
        max_epochs=1,
        limit_train_batches=0,
        log_every_n_steps=50,
        check_val_every_n_epoch=1,
        enable_model_summary=False,
        logger=False,
    )

    print(f"[member {version}] starting Laplace fit")
    trainer.fit(laplace_model, datamodule=datamodule)
    print(f"[member {version}] finished Laplace fit")

    out_dir = OUT_CHKP_DIR / f"version_{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / "last.ckpt"
    trainer.save_checkpoint(str(out_ckpt))
    print(f"Saved Laplace-fitted member {version} to {out_ckpt}")


def main() -> None:
    for v in range(NUM_MEMBERS):
        fit_laplace_for_member(v)


if __name__ == "__main__":
    main()

