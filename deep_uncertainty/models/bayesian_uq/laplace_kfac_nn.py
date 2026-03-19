from typing import Any

import torch
from deep_uncertainty.models.double_poisson_nn import DoublePoissonNN

try:
    from laplace.utils.enums import PredType
except Exception:
    PredType = None  # type: ignore[misc, assignment]


class DoublePoissonKfacLaplaceNN(DoublePoissonNN):
    """Double Poisson NN with a KFAC Laplace approximation fitted after training.

    This wraps a standard `DoublePoissonNN` and, in `on_train_end`, fits a KFAC
    Laplace approximation using `laplace-torch`. At prediction time, the
    Laplace posterior is used to produce Bayesian predictions.

    Note: we use ``on_train_end`` rather than ``on_fit_end`` because Lightning's
    strategy teardown (which moves the model to CPU) runs *before*
    ``on_fit_end``.  Fitting the Laplace on CPU then evaluating on GPU causes a
    device mismatch inside the Kronecker-factored posterior precision.
    ``on_train_end`` fires while the model is still on the accelerator.
    """

    def __init__(
        self,
        laplace_prior_precision: float = 1.0,
        laplace_n_samples_predict: int = 50,
        laplace_subsample: int = 1,
        laplace_temperature: float = 1.0,
        laplace_subset_of_weights: str = "all",
        **kwargs: Any,
    ):
        self.laplace_prior_precision = laplace_prior_precision
        self.laplace_n_samples_predict = laplace_n_samples_predict
        self.laplace_subsample = laplace_subsample
        self.laplace_temperature = laplace_temperature
        self.laplace_subset_of_weights = laplace_subset_of_weights
        self.laplace = None
        super().__init__(**kwargs)

    def on_train_end(self) -> None:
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
            subset_of_weights=self.laplace_subset_of_weights,
            hessian_structure="kron",
            prior_precision=self.laplace_prior_precision,
            temperature=self.laplace_temperature,
        )

        device = next(self.parameters()).device

        class _Ensure2DTargets:
            """Wrap a DataLoader so targets are 2D and batch is on model device."""

            def __init__(self, loader):
                self._loader = loader
                self.dataset = loader.dataset

            def __iter__(self):
                for batch in self._loader:
                    x, y = batch[0], batch[1]
                    # Laplace runs outside Lightning's device-transfer loop, so
                    # explicitly move data to the model's current device.
                    x = x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x
                    y = y.to(device, non_blocking=True) if isinstance(y, torch.Tensor) else y
                    if y.ndim == 1:
                        y = y.unsqueeze(-1)
                    yield (x, y, *batch[2:]) if len(batch) > 2 else (x, y)

            def __len__(self):
                return len(self._loader)

        wrapped_loader = _Ensure2DTargets(train_loader)

        print("[Laplace] starting fit (subsample =", self.laplace_subsample, ")")
        if self.laplace_subsample <= 1:
            self.laplace.fit(wrapped_loader, progress_bar=True)
        else:
            subsampled_batches = []
            for i, batch in enumerate(wrapped_loader):
                if i % self.laplace_subsample == 0:
                    subsampled_batches.append(batch)
            # Wrap subsampled list in a minimal object with a dataset attribute for Laplace
            class _SubsampledLoader:
                def __init__(self, batches, dataset):
                    self._batches = batches
                    self.dataset = dataset

                def __iter__(self):
                    return iter(self._batches)

                def __len__(self):
                    return len(self._batches)

            subsampled_loader = _SubsampledLoader(subsampled_batches, wrapped_loader.dataset)
            self.laplace.fit(subsampled_loader, progress_bar=True)
        print("[Laplace] finished fit")

    def _sync_laplace_device(self) -> None:
        """Move Laplace posterior internals to the model's current device.

        The Laplace object stores raw tensors (eigenvectors, eigenvalues,
        prior precision, etc.) that are not ``nn.Parameter``/buffers, so they
        are invisible to ``model.to(device)``.  This method patches them onto
        whatever device the model parameters currently live on.
        """
        if self.laplace is None:
            return
        device = next(self.parameters()).device

        def _on(t: torch.Tensor) -> bool:
            return t.device == device

        needs_sync = False
        H = self.laplace.H
        if hasattr(H, "eigenvectors") and not _on(H.eigenvectors[0][0]):
            needs_sync = True
        for attr in ("mean", "loss", "_prior_precision", "_sigma_noise", "_prior_mean"):
            t = getattr(self.laplace, attr, None)
            if isinstance(t, torch.Tensor) and not _on(t):
                needs_sync = True
                break

        if not needs_sync:
            return

        if hasattr(H, "eigenvectors"):
            for i, Qs in enumerate(H.eigenvectors):
                H.eigenvectors[i] = tuple(Q.to(device) for Q in Qs)
            for i, ls in enumerate(H.eigenvalues):
                H.eigenvalues[i] = tuple(l.to(device) for l in ls)
            H.deltas = H.deltas.to(device)

        if hasattr(self.laplace, "H_facs") and self.laplace.H_facs is not None:
            for kfac in self.laplace.H_facs.kfacs:
                for j in range(len(kfac)):
                    kfac[j] = kfac[j].to(device)

        for attr in ("mean", "loss", "_prior_precision", "_sigma_noise", "_prior_mean"):
            t = getattr(self.laplace, attr, None)
            if isinstance(t, torch.Tensor):
                setattr(self.laplace, attr, t.to(device))

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Bayesian prediction using the Laplace posterior if available."""
        if self.laplace is None:
            return super().predict(x)

        self._sync_laplace_device()
        self.eval()
        pred_type = PredType.GLM if PredType is not None else "glm"
        with torch.no_grad():
            f_samples = self.laplace.functional_samples(
                x, pred_type=pred_type, n_samples=self.laplace_n_samples_predict,
                diagonal_output=True,
            )
            y_hat = torch.exp(f_samples)
            return y_hat.mean(dim=0)

    def predict_samples(self, x: torch.Tensor, n_samples: int | None = None) -> torch.Tensor:
        """Return raw Laplace posterior samples without averaging.

        Args:
            x: Batched input tensor, with shape (N, ...).
            n_samples: Number of posterior samples to draw. Defaults to ``laplace_n_samples_predict``.

        Returns:
            torch.Tensor: Output samples with shape (n_samples, N, 2) where last dim is (mu, phi).
        """
        if self.laplace is None:
            return super().predict(x).unsqueeze(0)
        n = n_samples or self.laplace_n_samples_predict
        self._sync_laplace_device()
        self.eval()
        pred_type = PredType.GLM if PredType is not None else "glm"
        with torch.no_grad():
            f_samples = self.laplace.functional_samples(
                x, pred_type=pred_type, n_samples=n, diagonal_output=True,
            )
            return torch.exp(f_samples)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["laplace_subset_of_weights"] = getattr(
            self, "laplace_subset_of_weights", "all"
        )
        if self.laplace is not None:
            try:
                checkpoint["laplace_state"] = self.laplace.state_dict()
            except Exception:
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
            self.laplace = None
            return

        subset_of_weights = checkpoint.get("laplace_subset_of_weights")
        if subset_of_weights is None:
            mean_tensor = state.get("mean")
            n_params = mean_tensor.numel() if isinstance(mean_tensor, torch.Tensor) else 0
            subset_of_weights = "last_layer" if n_params < 10000 else "all"
        self.laplace = Laplace(
            self,
            likelihood="regression",
            subset_of_weights=subset_of_weights,
            hessian_structure="kron",
            prior_precision=self.laplace_prior_precision,
            temperature=self.laplace_temperature,
        )
        self.laplace.load_state_dict(state)

