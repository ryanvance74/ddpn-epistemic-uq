from deep_uncertainty.models.bayesian_uq.bayesian_nn import DoublePoissonBayesianNN
from typing import Any, Dict, Optional
import torch
import numpy as np
import posteriors
from deep_uncertainty.training.losses import double_poisson_nll as nll

class SGMCMCDoublePoissonNN(DoublePoissonBayesianNN):

    def __init__(self, burn_in, sample_interval, n_data, method, build_params, **kwargs):
        self.burn_in = burn_in
        self.sample_interval = sample_interval
        self.samples = []
        self.n_data = n_data
        self.method = method
        self.build_params = build_params
        self.mcmc_step = 0
        super().__init__(**kwargs)

    def training_step(self, batch: Any, batch_idx: int):
        x_batch, y_batch = batch
        
        self.posterior_state, _ = self.posterior_transform.update(self.posterior_state, (x_batch, y_batch))

        has_nan = any(torch.isnan(p).any() for p in self.posterior_state.params.values())
        if has_nan:
            print(f"!!! NaN detected in model weights at step {self.mcmc_step}. "
                  f"Chain has diverged — stopping training early.")
            self.trainer.should_stop = True
            return

        if self.mcmc_step < 5 or self.mcmc_step % 500 == 0:
            max_abs = max(p.abs().max().item() for p in self.posterior_state.params.values())
            print(f"Step {self.mcmc_step}: max|param|={max_abs:.6f}")

        if self.mcmc_step > self.burn_in and self.mcmc_step % self.sample_interval == 0:
            current_params = {k: v.detach().clone().cpu() for k, v in self.posterior_state.params.items()}
            self.samples.append(current_params)
            print(f"Saved {len(self.samples)} SGMCMC samples.")
        self.mcmc_step += 1
        

        
    def _sample_parameters(self, i) -> Optional[Dict[str, torch.Tensor]]:
        """
        Unlike Laplace and VI, SGMCMC collects samples from the Markov Chain process during training time.
        Laplace and VI fit a distribution during training then sample from it at inference time.
        """
        if not self.samples:
            return {k: v.detach().clone() for k, v in self.named_parameters()}
        device = next(self.parameters()).device
        trainable_params = {k: v.to(device) for k, v in self.samples[i % len(self.samples)].items()}
        return {**self._frozen_params, **trainable_params}
    
    def _log_posterior(self, params, batch):
        x_batch, y_batch = batch

        all_params = {**self._frozen_params, **params}
        output = self.functional(all_params, x_batch)

        log_lik = - nll(output, y_batch.view(-1, 1).float()) * self.n_data / len(x_batch)
        log_prior = posteriors.utils.diag_normal_log_prob(params, mean=0.0, sd_diag=0.5)
        return log_lik + log_prior, torch.tensor([])
    
    def init_posterior(self):
        """
        Subclasses must define the 'posteriors' transform (VI, Laplace, etc.)
        and initialize self.posterior_state here.
        """
        if self.method == 'sgld':
            self.posterior_transform = posteriors.sgmcmc.sgld.build(self._log_posterior, **self.build_params)
        elif self.method == 'sghmc':
            self.posterior_transform = posteriors.sgmcmc.sghmc.build(self._log_posterior, **self.build_params)
        else:
            raise NotImplementedError
        
        device = next(self.parameters()).device
        self._frozen_params = {
            name: p.detach().clone().to(device)
            for name, p in self.named_parameters() if not p.requires_grad
        }
        init_params = {
            name: p.detach().clone()
            for name, p in self.named_parameters() if p.requires_grad
        }
        self.posterior_state = self.posterior_transform.init(init_params)

    def on_train_epoch_start(self):
        """
        Dynamically enable/disable validation based on burn-in status.
        """
        if self.global_step <= self.burn_in + self.sample_interval:
            self.trainer.limit_val_batches = 0.0
        else:
            self.trainer.limit_val_batches = 1.0
    
    def on_fit_start(self) -> None:
        """
        Initialize the posterior distribution.
        """
        self.init_posterior()

    def on_save_checkpoint(self, checkpoint):
        # Save the list of samples to the checkpoint dictionary
        print(f"DEBUG: Saving {len(self.samples)} SGMCMC samples.")
        checkpoint["posterior_samples"] = [{k: v.cpu() for k, v in s.items()} for s in self.samples]

    def on_load_checkpoint(self, checkpoint):
        self.samples = checkpoint.get("posterior_samples", [])
        print(f"DEBUG: Loaded {len(self.samples)} SGMCMC samples.")
        self._frozen_params = {
            name: p.detach().clone()
            for name, p in self.named_parameters() if not p.requires_grad
        }
