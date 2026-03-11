from typing import Any

import torch
from deep_uncertainty.models.double_poisson_nn import DoublePoissonNN


class DoublePoissonKfacLaplaceNN(DoublePoissonNN):
    """Double Poisson NN with a KFAC Laplace approximation fitted after training.

    This wraps a standard `DoublePoissonNN` and, in `on_fit_end`, fits a KFAC
    Laplace approximation using `laplace-torch`. At prediction time, the
    Laplace posterior is used to produce Bayesian predictions.
    """

    def __init__(
        self,
        laplace_prior_precision: float = 1.0,
        laplace_n_samples_predict: int = 50,
        laplace_subsample: int = 1,
        laplace_temperature: float = 1.0,
        **kwargs: Any,
    ):
        self.laplace_prior_precision = laplace_prior_precision
        self.laplace_n_samples_predict = laplace_n_samples_predict
        self.laplace_subsample = laplace_subsample
        self.laplace_temperature = laplace_temperature
        self.laplace = None
        super().__init__(**kwargs)

    def on_fit_end(self) -> None:
        """Fit a KFAC Laplace approximation on the training data."""
        try:
            from laplace import Laplace
        except Exception as e:  # pragma: no cover - environment-specific import
            raise RuntimeError(
                "laplace-torch is required for DoublePoissonKfacLaplaceNN but could not be imported. "
                "Please ensure laplace-torch and its dependencies are installed in the 'bayesian_uq' "
                "environment."
            ) from e

        datamodule = self.trainer.datamodule
        datamodule.setup(stage="fit")
        train_loader = datamodule.train_dataloader()

        self.laplace = Laplace(
            self,
            likelihood="regression",
            subset_of_weights="all",
            hessian_structure="kron",
            prior_precision=self.laplace_prior_precision,
            temperature=self.laplace_temperature,
        )

        if self.laplace_subsample <= 1:
            self.laplace.fit(train_loader)
        else:
            # Subsample batches deterministically for curvature estimation.
            subsampled_batches = []
            for i, batch in enumerate(train_loader):
                if i % self.laplace_subsample == 0:
                    subsampled_batches.append(batch)
            self.laplace.fit(subsampled_batches)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Bayesian prediction using the Laplace posterior if available."""
        if self.laplace is None:
            # Fallback to deterministic prediction.
            return super().predict(x)

        self.eval()
        with torch.no_grad():
            # Laplace operates in terms of the model's outputs (logmu, logphi).
            # We draw predictive samples and then exponentiate to get (mu, phi).
            f_samples = self.laplace(functional=self._forward_impl, x=x, n_samples=self.laplace_n_samples_predict)
            # Shape: (n_samples, batch, 2)
            y_hat = torch.exp(f_samples)
            return y_hat.mean(dim=0)

    def on_save_checkpoint(self, checkpoint):
        if self.laplace is not None:
            try:
                checkpoint["laplace_state"] = self.laplace.state_dict()
            except Exception:
                # If serialization fails, skip saving Laplace state.
                checkpoint["laplace_state"] = None
        else:
            checkpoint["laplace_state"] = None

    def on_load_checkpoint(self, checkpoint):
        state = checkpoint.get("laplace_state")
        if state is None:
            self.laplace = None
            return
        try:
            from laplace import Laplace
        except Exception:
            # If laplace-torch is not available at load time, skip restoring.
            self.laplace = None
            return

        self.laplace = Laplace(
            self,
            likelihood="regression",
            subset_of_weights="all",
            hessian_structure="kron",
            prior_precision=self.laplace_prior_precision,
            temperature=self.laplace_temperature,
        )
        self.laplace.load_state_dict(state)

