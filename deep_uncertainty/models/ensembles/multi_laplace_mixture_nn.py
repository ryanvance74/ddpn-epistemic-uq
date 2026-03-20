import torch

from deep_uncertainty.models.bayesian_uq.laplace_kfac_nn import DoublePoissonKfacLaplaceNN
from deep_uncertainty.models.ensembles.double_poisson_mixture_nn import DoublePoissonMixtureNN
from deep_uncertainty.random_variables import DiscreteMixture
from deep_uncertainty.random_variables import DoublePoisson


class MultiLaplaceMixtureNN(DoublePoissonMixtureNN):
    """Multi-Laplace ensemble: a mixture of DoublePoissonKfacLaplaceNN members.

    The posterior is treated as a Mixture of Gaussians in weight space. At
    prediction time, S total samples are drawn from the MoG (split evenly
    across members) and each sample produces a DoublePoisson distribution.
    These are combined into a uniform discrete mixture for evaluation.
    """

    member_type = DoublePoissonKfacLaplaceNN

    def __init__(self, members: list[DoublePoissonKfacLaplaceNN], n_samples: int = 100):
        super().__init__(members=members)
        self.n_samples = n_samples

    def _predict_impl(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        samples_per_member = self.n_samples // len(self.members)
        dists = []
        means = []
        variances = []

        for member in self.members:
            # Prefer shape: (samples_per_member, batch, 2), but some paths may
            # return just (batch, 2). Normalize to always have a leading
            # sample dimension.
            samples = member.predict_samples(x, n_samples=samples_per_member)
            if samples.dim() == 2:
                samples = samples.unsqueeze(0)
            # Sanitize: NaN/Inf from Laplace samples (e.g. last_N with unstable prec) → safe defaults
            raw = torch.nan_to_num(samples, nan=1.0, posinf=500.0, neginf=1e-4)
            mu_s = raw[..., 0].clamp(min=1e-4, max=500)
            phi_s = raw[..., 1].clamp(min=1e-4, max=500)
            for i in range(mu_s.shape[0]):
                mu_i, phi_i = mu_s[i], phi_s[i]
                means.append(mu_i)
                variances.append(mu_i / phi_i)
                dists.append(DoublePoisson(mu=mu_i, phi=phi_i))

        mixture = DiscreteMixture(distributions=dists, weights=torch.ones(len(dists)))
        probabilities = mixture.pmf(
            torch.arange(self.max_value).unsqueeze(1)
        ).transpose(0, 1)

        means = torch.stack(means, dim=1)
        variances = torch.stack(variances, dim=1)
        aleatoric = variances.mean(dim=1)
        epistemic = means.var(dim=1)
        uncertainties = torch.stack([aleatoric, epistemic], dim=1)

        return probabilities, uncertainties

    @classmethod
    def from_config(cls, config):
        # weights_only=False: checkpoints may contain custom classes (e.g. ViT) and
        # must be unpickled; we only load from trusted project checkpoints.
        members = [
            DoublePoissonKfacLaplaceNN.load_from_checkpoint(
                p, weights_only=False, map_location="cpu"
            )
            for p in config.members
        ]
        n_samples = config.source_dict.get("n_samples", 100)
        return cls(members=members, n_samples=n_samples)
