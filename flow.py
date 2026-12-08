"""Rectified-flow training and deterministic Euler sampling for clean SST prediction."""

from dataclasses import dataclass

import torch


@dataclass
class FlowConfig:
    sampling_steps: int = 32
    max_timesteps: int = 100
    t_eps: float = 1e-4
    mean_variance_net: bool = True


class RectifiedFlow:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.cfg = FlowConfig(**{k: cfg[k] for k in FlowConfig.__annotations__ if k in cfg})
        if cfg.get("predict", "clean") != "clean" or cfg.get("projection", False):
            raise ValueError("RUMI-SST uses clean prediction without known-pixel projection")
        if self.cfg.max_timesteps < 2 or self.cfg.t_eps <= 0:
            raise ValueError("max_timesteps must be at least two and t_eps must be positive")

    @classmethod
    def for_model(cls, cfg, model):
        return cls({**cfg, "mean_variance_net": model.mean_variance_net})

    def training_times(self, batch_size, device, *, generator=None):
        # Keep the velocity denominator away from zero during training.
        return torch.rand(batch_size, device=device, generator=generator) * (1 - 1 / self.cfg.max_timesteps)

    def _predict(self, model, state, t, data):
        output = model(state, t, data)
        if self.cfg.mean_variance_net:
            if output.shape != (2, *state.shape):
                raise ValueError("The variance head must return a stacked endpoint mean and standard deviation")
            return output[0].float(), output[1].float()
        if output.shape != state.shape:
            raise ValueError("Mean-only training expects a single endpoint prediction")
        return output, None

    def loss_and_estimate(self, model, batch, *, noise=None, times=None, evaluation_mask=None,
                          project_estimate=False):
        if project_estimate:
            raise ValueError("The published model uses no known-pixel projection")
        target = batch["data"].float()
        ocean = batch["ocean_mask"].float()
        mask = (batch["supervision_mask"] * ocean).clamp(0, 1)
        if evaluation_mask is not None:
            mask = mask * evaluation_mask
        target = target * ocean
        z = (torch.randn_like(target) if noise is None else noise.to(target)) * ocean
        t = self.training_times(len(z), z.device) if times is None else times.to(target)
        if z.shape != target.shape or t.shape != (len(z),):
            raise ValueError("Noise must match target SST and times must contain one value per patch")
        tau = t[:, None, None, None]
        state = (1 - tau) * z + tau * target
        inputs = {k: v for k, v in batch.items() if torch.is_tensor(v)}
        mean, std = self._predict(model, state, t, inputs)
        mean = mean * ocean
        remaining = (1 - tau).clamp_min(self.cfg.t_eps)
        velocity = (mean - state) / remaining
        truth = target - z
        count = mask.sum().clamp_min(1)
        velocity_mse = ((velocity - truth).square() * mask).sum() / count
        endpoint_mse = ((mean - target).square() * mask).sum() / count
        loss = velocity_mse
        stats = {"clean_loss": endpoint_mse.detach(), "velocity_loss": velocity_mse.detach(),
                 "train_mask_pixels": mask.sum().detach()}
        if std is not None:
            valid = mask > 0
            # Velocity NLL. Land would otherwise give zero Gaussian scale.
            v_mean = torch.where(valid, velocity.float(), 0.)
            v_std = torch.where(valid, std * remaining.reciprocal(), 1.)
            v_target = torch.where(valid, truth, 0.)
            distribution = torch.distributions.Normal(v_mean, v_std, validate_args=False)
            loss = (-distribution.log_prob(v_target) * mask).sum() / count
            stats["gaussian_nll"] = loss.detach()
            stats["predicted_clean_std"] = ((std * mask).sum() / count).detach()
        stats["flow_loss"] = loss.detach()
        return loss, stats, mean

    def loss(self, model, batch):
        loss, stats, _ = self.loss_and_estimate(model, batch)
        return loss, stats

    @torch.no_grad()
    def sample(self, model, batch, *, steps=None, noise=None, generator=None, step_observer=None):
        """Return one normalized SST trajectory endpoint.

        The optional observer receives (step, time, clean_mean, clean_std) at each
        Euler evaluation, before updating the state. Head outputs are normalized.
        """
        steps = self.cfg.sampling_steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError("At least one sampling step is required")
        background = batch["background"].float()
        ocean = batch["ocean_mask"].float()
        if noise is None:
            noise = torch.randn(background.shape, device=background.device, dtype=background.dtype,
                                generator=generator)
        if noise.shape != background.shape:
            raise ValueError("Initial noise must have the same shape as background SST")
        state = noise.to(background) * ocean
        inputs = {k: v for k, v in batch.items() if torch.is_tensor(v)}
        was_training = model.training
        model.eval()
        try:
            for k in range(steps):
                tau = k / steps
                t = state.new_full((len(state),), tau)
                mean, std = self._predict(model, state, t, inputs)
                mean = mean * ocean
                if step_observer is not None:
                    step_observer(k, tau, mean, std)
                velocity = (mean - state) / (1 - t[:, None, None, None]).clamp_min(self.cfg.t_eps)
                dt = (k + 1) / steps - tau
                state = (state + dt * (velocity * ocean)) * ocean
            return state
        finally:
            model.train(was_training)

    @staticmethod
    def decode(sample, batch):
        """Inverse the background patch's affine SST normalization (degrees Celsius)."""
        lower = batch["norm_min"].to(sample).reshape(-1, 1, 1, 1)
        upper = batch["norm_max"].to(sample).reshape(-1, 1, 1, 1)
        sst = (sample.float() + 1) / 2 * (upper - lower).clamp_min(1e-6) + lower
        return sst * (1 - batch["land_mask"])
