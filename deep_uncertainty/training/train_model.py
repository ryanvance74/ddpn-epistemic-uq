import math
from argparse import ArgumentParser
from argparse import Namespace
from pathlib import Path

import lightning as L
from lightning.pytorch.loggers import CSVLogger

from deep_uncertainty.enums import HeadType
from deep_uncertainty.models import DoublePoissonNN
from deep_uncertainty.utils.configs import TrainingConfig
from deep_uncertainty.utils.experiment_utils import fix_random_seed
from deep_uncertainty.utils.experiment_utils import get_chkp_callbacks
from deep_uncertainty.utils.experiment_utils import get_datamodule
from deep_uncertainty.utils.experiment_utils import get_model


def main(config: TrainingConfig):

    fix_random_seed(config.random_seed)

    datamodule = get_datamodule(
        config.dataset_type,
        config.dataset_spec,
        config.batch_size,
    )

    project_root = Path(__file__).resolve().parent.parent.parent

    for i in range(config.num_trials):

        model = get_model(config)

        # Load pretrained weights for SGMCMC when init_from_checkpoint is set (head-only SGLD)
        init_ckpt = getattr(config, "mcmc_init_from_checkpoint", None)
        if (
            init_ckpt is not None
            and config.head_type == HeadType.DOUBLE_POISSON_SGMCMC
        ):
            ckpt_path = str(init_ckpt).replace("{trial}", str(i))
            if not Path(ckpt_path).is_absolute():
                ckpt_path = str(project_root / ckpt_path)
            print(f"Loading pretrained weights from {ckpt_path} (backbone will be frozen)")
            pretrained = DoublePoissonNN.load_from_checkpoint(
                ckpt_path, map_location="cpu", weights_only=False
            )
            model.load_state_dict(pretrained.state_dict(), strict=True)

        chkp_dir = config.chkp_dir / config.experiment_name / f"version_{i}"
        chkp_callbacks = get_chkp_callbacks(chkp_dir, config.chkp_freq)
        logger = CSVLogger(save_dir=config.log_dir, name=config.experiment_name)

        trainer = L.Trainer(
            accelerator=config.accelerator_type.value,
            min_epochs=config.num_epochs,
            max_epochs=config.num_epochs,
            log_every_n_steps=5,
            check_val_every_n_epoch=math.ceil(config.num_epochs / 200),
            enable_model_summary=False,
            callbacks=chkp_callbacks,
            logger=logger,
            precision=config.precision,
            accumulate_grad_batches=config.accumulate_grad_batches,
        )
        trainer.fit(model=model, datamodule=datamodule)

        has_laplace = (hasattr(model, "laplace_state") and model.laplace_state is not None) or (
            hasattr(model, "laplace") and model.laplace is not None
        )
        if has_laplace:
            trainer.save_checkpoint(chkp_dir / "last.ckpt")


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--config", type=str)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(TrainingConfig.from_yaml(args.config))
