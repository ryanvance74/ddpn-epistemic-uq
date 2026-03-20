"""Combined training and validation evaluation for Laplace KFAC models.

Usage:
    python laplace_train_eval.py --config CONFIG_PATH --metrics-out METRICS_PATH
"""

import argparse
import math
import sys

import lightning as L
import yaml

from deep_uncertainty.utils.configs import TrainingConfig
from deep_uncertainty.utils.experiment_utils import (
    fix_random_seed,
    get_chkp_callbacks,
    get_datamodule,
    get_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--metrics-out", type=str, required=True)
    args = parser.parse_args()

    config = TrainingConfig.from_yaml(args.config)
    fix_random_seed(config.random_seed)
    datamodule = get_datamodule(config.dataset_type, config.dataset_spec, config.batch_size)

    model = get_model(config)
    chkp_dir = config.chkp_dir / config.experiment_name / "version_0"
    chkp_callbacks = get_chkp_callbacks(chkp_dir, config.chkp_freq)

    trainer = L.Trainer(
        accelerator=config.accelerator_type.value,
        min_epochs=config.num_epochs,
        max_epochs=config.num_epochs,
        log_every_n_steps=5,
        check_val_every_n_epoch=math.ceil(config.num_epochs / 200),
        enable_model_summary=False,
        callbacks=chkp_callbacks,
        logger=False,
        precision=config.precision,
        accumulate_grad_batches=config.accumulate_grad_batches,
    )
    trainer.fit(model=model, datamodule=datamodule)

    has_laplace = (hasattr(model, "laplace_state") and model.laplace_state is not None) or (
        hasattr(model, "laplace") and model.laplace is not None
    )
    if has_laplace:
        trainer.save_checkpoint(str(chkp_dir / "last.ckpt"))

    datamodule.setup(stage="fit")
    val_loader = datamodule.val_dataloader()

    eval_accelerator = "cpu" if has_laplace else config.accelerator_type.value
    if eval_accelerator == "cpu":
        model = model.cpu()

    evaluator = L.Trainer(
        accelerator=eval_accelerator,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        devices=1,
        num_nodes=1,
    )
    metrics = evaluator.test(model=model, dataloaders=val_loader)[0]

    with open(args.metrics_out, "w") as f:
        yaml.dump(metrics, f)

    print(f"Metrics saved to {args.metrics_out}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
