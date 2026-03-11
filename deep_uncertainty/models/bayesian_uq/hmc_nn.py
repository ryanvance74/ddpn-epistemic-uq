from typing import Any, Dict, Optional

import torch
import hamiltorch
from deep_uncertainty.models.bayesian_uq.bayesian_nn import DoublePoissonBayesianNN
from deep_uncertainty.training.losses import double_poisson_nll as nll


class HMCDoublePoissonNN(DoublePoissonBayesianNN):
    """Bayesian Double Poisson NN with full-batch HMC sampling via hamiltorch.

    Unlike SGLD/SGHMC which collect samples during mini-batch training, HMC
    runs its own sampling loop over the full dataset. The entire HMC procedure
    executes in ``on_fit_start`` before the Lightning training loop begins,
    then stops training immediately.
    """

    SAMPLER_MAP = {
        "hmc": hamiltorch.Sampler.HMC,
        "nuts": hamiltorch.Sampler.HMC_NUTS,
    }

    def __init__(
        self,
        num_hmc_samples: int,
        step_size: float,
        num_steps_per_sample: int,
        hmc_burn: int,
        prior_std: float,
        sampler: str = "hmc",
        thin: int = 1,
        **kwargs,
    ):
        self.num_hmc_samples = num_hmc_samples
        self.step_size = step_size
        self.num_steps_per_sample = num_steps_per_sample
        self.hmc_burn = hmc_burn
        self.prior_std = prior_std
        self.thin = thin
        if sampler not in self.SAMPLER_MAP:
            raise ValueError(f"Unknown sampler '{sampler}'. Use 'hmc' or 'nuts'.")
        self.sampler_type = self.SAMPLER_MAP[sampler]
        self.sampler_name = sampler
        self.samples = []
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # Parameter flattening / unflattening helpers
    # ------------------------------------------------------------------

    def _get_param_structure(self):
        """Return (names, shapes) mirroring the order of model.parameters()."""
        names = []
        shapes = []
        for name, p in self.named_parameters():
            names.append(name)
            shapes.append(p.shape)
        return names, shapes

    def _unflatten_to_dict(self, flat_params: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Convert a 1-d parameter vector back to a ``{name: tensor}`` dict."""
        names, shapes = self._get_param_structure()
        param_dict = {}
        offset = 0
        for name, shape in zip(names, shapes):
            numel = 1
            for s in shape:
                numel *= s
            param_dict[name] = flat_params[offset : offset + numel].view(shape)
            offset += numel
        return param_dict

    # ------------------------------------------------------------------
    # HMC sampling
    # ------------------------------------------------------------------

    def on_fit_start(self) -> None:
        """Run full-batch HMC sampling, then stop the Lightning training loop."""
        device = next(self.parameters()).device

        x_all, y_all = self._collect_training_data(device)
        n_data = x_all.shape[0]

        tau_prior = 1.0 / (self.prior_std ** 2)

        def log_prob_func(flat_params):
            params_dict = self._unflatten_to_dict(flat_params)
            output = self.functional(params_dict, x_all)
            log_lik = -nll(output, y_all.view(-1, 1).float()) * n_data
            log_prior = -0.5 * tau_prior * flat_params.dot(flat_params)
            return log_lik + log_prior

        params_init = hamiltorch.util.flatten(self).to(device).clone()

        print(
            f"Starting {self.sampler_name.upper()}: {self.num_hmc_samples} samples, "
            f"step_size={self.step_size}, L={self.num_steps_per_sample}, "
            f"burn={self.hmc_burn}, thin={self.thin}, prior_std={self.prior_std}, "
            f"n_params={params_init.numel()}, n_data={n_data}"
        )

        flat_samples = hamiltorch.sample(
            log_prob_func=log_prob_func,
            params_init=params_init,
            num_samples=self.num_hmc_samples,
            step_size=self.step_size,
            num_steps_per_sample=self.num_steps_per_sample,
            burn=self.hmc_burn,
            sampler=self.sampler_type,
            store_on_GPU=(device.type == "cuda"),
        )

        thinned = flat_samples[::self.thin]
        self.samples = [
            {k: v.detach().clone() for k, v in self._unflatten_to_dict(s).items()}
            for s in thinned
        ]
        print(
            f"{self.sampler_name.upper()} complete. "
            f"{len(flat_samples)} raw samples, kept {len(self.samples)} after thinning."
        )

        self.trainer.should_stop = True

    def _collect_training_data(self, device: torch.device):
        """Load the entire training set into a single (X, Y) pair on ``device``."""
        datamodule = self.trainer.datamodule
        datamodule.setup(stage="fit")
        loader = datamodule.train_dataloader()
        xs, ys = [], []
        for x_batch, y_batch in loader:
            xs.append(x_batch)
            ys.append(y_batch)
        return torch.cat(xs).to(device), torch.cat(ys).to(device)

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def training_step(self, batch: Any, batch_idx: int):
        return None

    def _sample_parameters(self, i) -> Optional[Dict[str, torch.Tensor]]:
        if not self.samples:
            return {k: v.detach().clone() for k, v in self.named_parameters()}
        return self.samples[i % len(self.samples)]

    def init_posterior(self):
        pass

    # ------------------------------------------------------------------
    # Checkpoint hooks (same pattern as SGMCMCDoublePoissonNN)
    # ------------------------------------------------------------------

    def on_save_checkpoint(self, checkpoint):
        print(f"Saving {len(self.samples)} HMC posterior samples to checkpoint.")
        checkpoint["posterior_samples"] = [
            {k: v.cpu() for k, v in s.items()} for s in self.samples
        ]

    def on_load_checkpoint(self, checkpoint):
        self.samples = checkpoint.get("posterior_samples", [])
        print(f"Loaded {len(self.samples)} HMC posterior samples from checkpoint.")
