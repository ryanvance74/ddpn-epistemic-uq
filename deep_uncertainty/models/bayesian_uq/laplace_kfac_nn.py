"""Double Poisson Laplace approximation using the Posteriors library.

Uses posteriors.laplace (diag_fisher, dense_fisher, etc.) with the double Poisson NLL,
enabling proper likelihood-based Laplace approximation.
"""

from typing import Any

import torch
import torch.func
from optree import tree_map
from optree.integrations.torch import tree_ravel

from deep_uncertainty.models.double_poisson_nn import DoublePoissonNN
from deep_uncertainty.training.losses import double_poisson_nll

import posteriors
from posteriors.laplace import diag_fisher
from posteriors.laplace import dense_fisher
from posteriors.laplace import dense_ggn


def _get_laplace_params(
    model: torch.nn.Module,
    subset_of_weights: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split params into Laplace (trainable) and frozen based on subset_of_weights.

    Supported values:
        - "all": all parameters
        - "last_layer": only head.* params
        - "last_N": last N parameter tensors (e.g. "last_5" = head + last 4 backbone tensors)
    """
    all_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    if subset_of_weights == "all":
        return all_params, {}
    if subset_of_weights == "last_layer":
        laplace_params = {n: p for n, p in all_params.items() if n.startswith("head.")}
        frozen_params = {n: p for n, p in all_params.items() if n not in laplace_params}
        return laplace_params, frozen_params
    if subset_of_weights.startswith("last_"):
        try:
            k = int(subset_of_weights[5:])
        except ValueError:
            raise ValueError(
                f"subset_of_weights 'last_N' requires N to be an integer, got {subset_of_weights!r}"
            )
        items = list(all_params.items())
        laplace_params = dict(items[-k:])
        frozen_params = {n: p for n, p in all_params.items() if n not in laplace_params}
        return laplace_params, frozen_params
    raise ValueError(
        f"subset_of_weights must be 'all', 'last_layer', or 'last_N', got {subset_of_weights!r}"
    )


_CURVATURE_MODULES = {
    "diag_fisher": diag_fisher,
    "dense_fisher": dense_fisher,
    "dense_ggn": dense_ggn,
}


class DoublePoissonKfacLaplaceNN(DoublePoissonNN):
    """Double Poisson NN with a Laplace approximation fitted after training.

    Uses the Posteriors library with configurable curvature (diag_fisher, dense_fisher,
    dense_ggn) and the double Poisson NLL. At prediction time, samples from the Laplace
    posterior produce Bayesian predictions.
    """

    def __init__(
        self,
        laplace_prior_precision: float = 1.0,
        laplace_n_samples_predict: int = 50,
        laplace_subsample: int = 1,
        laplace_temperature: float = 1.0,
        laplace_subset_of_weights: str = "all",
        laplace_curvature: str = "diag_fisher",
        **kwargs: Any,
    ):
        self.laplace_prior_precision = laplace_prior_precision
        self.laplace_n_samples_predict = laplace_n_samples_predict
        self.laplace_subsample = laplace_subsample
        self.laplace_temperature = laplace_temperature
        self.laplace_subset_of_weights = laplace_subset_of_weights
        self.laplace_curvature = laplace_curvature
        self.laplace_state = None
        self._laplace_frozen_params = {}
        self._n_data = None
        super().__init__(**kwargs)

    def _functional_forward(
        self, params: dict[str, torch.Tensor], x: torch.Tensor
    ) -> torch.Tensor:
        """Stateless forward with given params (for Laplace sampling)."""
        return torch.func.functional_call(self, params, (x,))

    def _log_posterior(
        self, params: dict[str, torch.Tensor], batch: tuple
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log likelihood for Posteriors Laplace (prior added via init_prec)."""
        x_batch, y_batch = batch
        full_params = {**self._laplace_frozen_params, **params}
        output = self._functional_forward(full_params, x_batch)
        y_2d = y_batch.view(-1, 1).float()
        nll = double_poisson_nll(output, y_2d)
        n_data = self._n_data or len(x_batch)
        log_lik = -nll * n_data / len(x_batch)
        if self.laplace_temperature != 1.0:
            log_lik = log_lik / self.laplace_temperature
        return log_lik, torch.tensor([], device=output.device)

    def _ggn_forward(
        self, params: dict[str, torch.Tensor], batch: tuple
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward for GGN: returns (output, aux)."""
        x_batch = batch[0]
        full_params = {**self._laplace_frozen_params, **params}
        output = self._functional_forward(full_params, x_batch)
        return output, torch.tensor([], device=output.device)

    def _outer_log_likelihood(self, output: torch.Tensor, batch: tuple) -> torch.Tensor:
        """Log likelihood for GGN (double Poisson NLL)."""
        y_2d = batch[1].view(-1, 1).float()
        nll = double_poisson_nll(output, y_2d)
        n_data = self._n_data or len(y_2d)
        log_lik = -nll * n_data / len(y_2d)
        if self.laplace_temperature != 1.0:
            log_lik = log_lik / self.laplace_temperature
        return log_lik

    def _get_laplace_transform(self):
        """Build the Posteriors Laplace transform based on curvature setting."""
        mod = _CURVATURE_MODULES.get(self.laplace_curvature)
        if mod is None:
            raise ValueError(
                f"laplace_curvature must be one of {list(_CURVATURE_MODULES.keys())}, "
                f"got {self.laplace_curvature!r}"
            )
        if self.laplace_curvature == "diag_fisher":
            return mod.build(
                self._log_posterior,
                per_sample=False,
                init_prec_diag=self.laplace_prior_precision,
            )
        elif self.laplace_curvature == "dense_fisher":
            return mod.build(
                self._log_posterior,
                per_sample=False,
                init_prec=self.laplace_prior_precision,
            )
        elif self.laplace_curvature == "dense_ggn":
            return mod.build(
                self._ggn_forward,
                self._outer_log_likelihood,
                init_prec=self.laplace_prior_precision,
            )
        else:
            raise ValueError(
                f"laplace_curvature must be one of {list(_CURVATURE_MODULES.keys())}, "
                f"got {self.laplace_curvature!r}"
            )

    def _sample_laplace(self, n: int) -> dict[str, torch.Tensor]:
        """Sample n parameter sets from the Laplace posterior."""
        if self.laplace_curvature in ("dense_fisher", "dense_ggn"):
            # posteriors dense_*.sample has a reshape bug (uses x.shape[-1:] instead of
            # x.shape[1:]) for params with multiple dimensions; use our own implementation
            return self._sample_dense_laplace(n)
        if self.laplace_curvature in ("diag_fisher", "diag_ggn"):
            # Clamp prec_diag to avoid inf/NaN when prec near zero (e.g. last_N with sparse grads)
            return self._sample_diag_laplace(n)
        mod = _CURVATURE_MODULES[self.laplace_curvature]
        return mod.sample(self.laplace_state, torch.Size([n]))

    def _sample_diag_laplace(self, n: int) -> dict[str, torch.Tensor]:
        """Sample from diagonal Laplace posterior with clamped prec for numerical stability."""
        from posteriors.utils import diag_normal_sample

        state = self.laplace_state
        # Handle NaN/Inf and near-zero prec (e.g. last_N with sparse grads)
        def _safe_prec(x: torch.Tensor) -> torch.Tensor:
            x = torch.nan_to_num(x, nan=1e-6, posinf=1e6, neginf=1e-6)
            return x.clamp(min=1e-6, max=1e10)

        prec_diag = tree_map(_safe_prec, state.prec_diag)
        sd_diag = tree_map(lambda x: x.sqrt().reciprocal(), prec_diag)
        return diag_normal_sample(state.params, sd_diag, sample_shape=torch.Size([n]))

    def _sample_dense_laplace(self, n: int) -> dict[str, torch.Tensor]:
        """Sample from dense Laplace posterior (workaround for posteriors reshape bug)."""
        state = self.laplace_state
        sample_shape = torch.Size([n])
        # Project to nearest positive-definite (GGN/Fisher can have negative eigenvalues)
        prec = state.prec.float()
        evals, evecs = torch.linalg.eigh(prec)
        evals = evals.clamp(min=1e-6)
        prec = (evecs * evals) @ evecs.T
        prec = prec.to(state.prec.dtype)
        samples = torch.distributions.MultivariateNormal(
            loc=torch.zeros(prec.shape[0], device=prec.device, dtype=prec.dtype),
            precision_matrix=prec,
            validate_args=False,
        ).sample(sample_shape)
        samples = samples.flatten(end_dim=-2)
        mean_flat, unravel_func = tree_ravel(state.params)
        samples = samples + mean_flat
        samples = torch.vmap(unravel_func)(samples)
        # Fix: use shape[1:] not shape[-1:] so multi-dim params (e.g. weight matrices) reshape correctly
        samples = tree_map(lambda x: x.reshape(sample_shape + x.shape[1:]), samples)
        return samples

    def on_train_end(self) -> None:
        """Fit Laplace approximation using Posteriors."""
        datamodule = self.trainer.datamodule
        datamodule.setup(stage="fit")
        train_loader = datamodule.train_dataloader()
        device = next(self.parameters()).device

        laplace_params, frozen_params = _get_laplace_params(
            self, self.laplace_subset_of_weights
        )
        self._laplace_frozen_params = {k: v.to(device) for k, v in frozen_params.items()}
        self._n_data = len(datamodule.train_dataloader().dataset)

        transform = self._get_laplace_transform()
        self.laplace_state = transform.init(laplace_params)

        # posteriors dense_fisher creates prec on CPU by default; move state to device
        if hasattr(self.laplace_state, "prec"):
            from posteriors.laplace.dense_fisher import DenseLaplaceState

            self.laplace_state = DenseLaplaceState(
                params=self.laplace_state.params,
                prec=self.laplace_state.prec.to(device),
                step=self.laplace_state.step.to(device),
            )

        class _BatchLoader:
            def __init__(self, loader, device, subsample):
                self._loader = loader
                self._device = device
                self._subsample = subsample

            def __iter__(self):
                for i, batch in enumerate(self._loader):
                    if self._subsample > 1 and i % self._subsample != 0:
                        continue
                    x, y = batch[0], batch[1]
                    x = x.to(self._device, non_blocking=True)
                    y = y.to(self._device, non_blocking=True)
                    if y.ndim == 1:
                        y = y.unsqueeze(-1)
                    yield (x, y)

            def __len__(self):
                n = len(self._loader)
                return (n + self._subsample - 1) // self._subsample if self._subsample > 1 else n

        wrapped_loader = _BatchLoader(
            train_loader, device, self.laplace_subsample
        )
        n_batches = len(wrapped_loader)
        print(f"[Laplace] starting fit (curvature={self.laplace_curvature}, subsample={self.laplace_subsample}, batches={n_batches})")
        for i, batch in enumerate(wrapped_loader):
            self.laplace_state, _ = transform.update(
                self.laplace_state, batch, inplace=True
            )
            if (i + 1) % max(1, n_batches // 10) == 0 or i == n_batches - 1:
                print(f"[Laplace] batch {i + 1}/{n_batches}")
        print("[Laplace] finished fit")

    def _predict_impl(self, x: torch.Tensor) -> torch.Tensor:
        """Bayesian prediction via MC averaging over Laplace posterior samples."""
        if self.laplace_state is None:
            return super()._predict_impl(x)

        device = x.device
        self.to(device)
        self.eval()
        n = self.laplace_n_samples_predict
        with torch.no_grad():
            samples = self._sample_laplace(n)
            outputs = []
            for i in range(n):
                sample_params = {k: v[i].to(device) for k, v in samples.items()}
                full_params = {
                    k: v.to(device) for k, v in self._laplace_frozen_params.items()
                }
                full_params.update(sample_params)
                out = self._functional_forward(full_params, x)
                outputs.append(torch.exp(out))
            return torch.stack(outputs).mean(dim=0)

    def predict_samples(
        self, x: torch.Tensor, n_samples: int | None = None
    ) -> torch.Tensor:
        """Return raw Laplace posterior samples without averaging."""
        if self.laplace_state is None:
            return super()._predict_impl(x).unsqueeze(0)
        n = n_samples or self.laplace_n_samples_predict
        device = x.device
        self.to(device)
        self.eval()
        with torch.no_grad():
            samples = self._sample_laplace(n)
            outputs = []
            for i in range(n):
                sample_params = {k: v[i].to(device) for k, v in samples.items()}
                full_params = {
                    k: v.to(device) for k, v in self._laplace_frozen_params.items()
                }
                full_params.update(sample_params)
                out = self._functional_forward(full_params, x)
                outputs.append(torch.exp(out))
            return torch.stack(outputs)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["laplace_subset_of_weights"] = getattr(
            self, "laplace_subset_of_weights", "all"
        )
        checkpoint["laplace_curvature"] = getattr(
            self, "laplace_curvature", "diag_fisher"
        )
        if self.laplace_state is not None:
            state_dict = {
                "params": {k: v.cpu() for k, v in self.laplace_state.params.items()},
                "step": self.laplace_state.step.cpu(),
            }
            if hasattr(self.laplace_state, "prec_diag"):
                state_dict["prec_diag"] = {
                    k: v.cpu() for k, v in self.laplace_state.prec_diag.items()
                }
            else:
                state_dict["prec"] = self.laplace_state.prec.cpu()
            checkpoint["laplace_state"] = state_dict
            checkpoint["laplace_frozen_params"] = {
                k: v.cpu() for k, v in self._laplace_frozen_params.items()
            }
        else:
            checkpoint["laplace_state"] = None
            checkpoint["laplace_frozen_params"] = None

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        state = checkpoint.get("laplace_state")
        if state is None:
            self.laplace_state = None
            self._laplace_frozen_params = {}
            print("[Laplace] No laplace_state in checkpoint → using base model (point estimate)")
            return
        frozen = checkpoint.get("laplace_frozen_params", {})
        self._laplace_frozen_params = frozen
        curvature = checkpoint.get("laplace_curvature", "diag_fisher")
        mod = _CURVATURE_MODULES.get(curvature, diag_fisher)
        params = state["params"]
        step = state.get("step", torch.tensor(1))
        if "prec_diag" in state:
            prec_diag = state["prec_diag"]
            self.laplace_state = diag_fisher.DiagLaplaceState(
                params=params, prec_diag=prec_diag, step=step
            )
        else:
            prec = state["prec"]
            from posteriors.laplace.dense_fisher import DenseLaplaceState

            self.laplace_state = DenseLaplaceState(
                params=params, prec=prec, step=step
            )
        print(f"[Laplace] Loaded {curvature} approximation from checkpoint → using posterior samples for prediction")
